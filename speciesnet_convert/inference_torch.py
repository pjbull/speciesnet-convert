import argparse
import csv
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import timm
import timm.data
import torch
import torchvision.transforms as transforms
from PIL import Image

from speciesnet_convert.megadetector_utils import load_megadetector, get_detection_crops

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def run_torch_inference(
    checkpoint_path: Path,
    image_files: List[Path],
    variant_override: str = None,
    verbose: bool = True,
    use_megadetector: bool = False,
    megadetector_threshold: float = 0.2,
    megadetector_model: str = "MDV5A",
    output_csv: Optional[Path] = None,
) -> Dict[str, Tuple[str, float, np.ndarray]]:
    """Run inference using PyTorch model and return results.

    Args:
        checkpoint_path: Path to the PyTorch checkpoint file (.pt)
        image_files: List of image file paths to process
        variant_override: Optional override for EfficientNetV2 variant
        verbose: If True, log each prediction. If False, only log summary info.
        use_megadetector: If True, use MegaDetector to detect bounding boxes and classify each crop
        megadetector_threshold: Confidence threshold for MegaDetector detections (default: 0.2)
        megadetector_model: MegaDetector model to use (default: "MDV5A")
        output_csv: Optional path to write CSV results file

    Returns:
        Dictionary mapping image filename to (predicted_label, confidence, probabilities_array)
        When use_megadetector is True, returns results for each detection crop.
    """
    if verbose:
        logging.info(f"Loading checkpoint from: {checkpoint_path}")
    try:
        # Load onto CPU first to avoid GPU memory issues if model is large or GPU is busy
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as e:
        logging.error(f"Failed to load checkpoint file: {e}", exc_info=True)
        return {}

    if "state_dict" not in checkpoint or "hyper_parameters" not in checkpoint:
        logging.error("Checkpoint file is missing 'state_dict' or 'hyper_parameters'.")
        return {}

    hparams = checkpoint["hyper_parameters"]

    # Extract hyperparameters
    try:
        # Prefer timm_name if available, otherwise construct from variant
        timm_model_name = hparams.get("timm_name")
        variant = hparams.get("variant")
        if variant_override:
            if verbose:
                logging.warning(
                    f"Overriding variant from checkpoint ('{variant}') with command line argument ('{variant_override}')"
                )
            variant = variant_override
            timm_model_name = f"tf_efficientnetv2_{variant}"  # Reconstruct timm name
        elif not timm_model_name and variant:
            timm_model_name = f"tf_efficientnetv2_{variant}"
            if verbose:
                logging.info(
                    f"Constructed timm name '{timm_model_name}' from variant '{variant}'."
                )
        elif not timm_model_name:
            raise KeyError(
                "Could not determine model name/variant from checkpoint hyperparameters."
            )

        num_classes = hparams["num_classes"]
        labels = hparams["labels"]  # Get the list of labels

        if not labels or len(labels) != num_classes:
            logging.error(
                f"Labels list in checkpoint is missing or length ({len(labels)}) doesn't match num_classes ({num_classes})."
            )
            return {}

        if verbose:
            logging.info(f"Model: {timm_model_name}, Num Classes: {num_classes}")

    except KeyError as e:
        logging.error(f"Checkpoint hyperparameters missing required key: {e}")
        return {}

    # Create model
    if verbose:
        logging.info(f"Creating timm model: {timm_model_name}")
    try:
        model = timm.create_model(
            timm_model_name, pretrained=False, num_classes=num_classes
        )
    except Exception as e:
        logging.error(
            f"Failed to create timm model '{timm_model_name}': {e}", exc_info=True
        )
        return {}

    # Load state dict
    if verbose:
        logging.info("Loading state_dict into model...")
    try:
        # strict=True ensures all keys match
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        if verbose:
            logging.info("State_dict loaded successfully.")
    except Exception as e:
        logging.error(f"Failed to load state_dict into model: {e}", exc_info=True)
        logging.error("Ensure the checkpoint corresponds to the model variant.")
        return {}

    # Prepare for inference
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()  # Set model to evaluation mode (disables dropout, uses running stats in BatchNorm)
    if verbose:
        logging.info(f"Using device: {device}")

    # Get appropriate transforms for the model - matches official SpeciesNet preprocessing
    try:
        transform = transforms.Compose(
            [
                transforms.Resize(
                    (480, 480),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.ToTensor(),  # Divides by 255, converts to [0, 1] range
                # No normalization - official code keeps values in [0, 1] range
            ]
        )
    except Exception as e:
        logging.error(
            f"Failed to get data config or transforms for the model: {e}", exc_info=True
        )
        return {}

    # Load MegaDetector if requested
    md_detector = None
    if use_megadetector:
        md_detector = load_megadetector(megadetector_model, verbose=verbose)
        if md_detector is None:
            return {}

    results = {}
    csv_rows = []  # Collect data for CSV output
    
    if verbose:
        logging.info("--- Running Inference on Images ---")

    with torch.no_grad():  # Disable gradient calculations
        for img_path in sorted(image_files):  # Sort for consistent order
            try:
                img = Image.open(img_path).convert("RGB")
                
                if use_megadetector and md_detector:
                    # Use MegaDetector to find bounding boxes and get crops
                    if verbose:
                        logging.info(f"  Running MegaDetector on {img_path.name}")
                    
                    crops = get_detection_crops(img, md_detector, megadetector_threshold, verbose)
                    
                    if len(crops) == 0:
                        if verbose:
                            logging.info(f"    No detections found, skipping {img_path.name}")
                        continue
                    
                    # Process each detection crop
                    for crop, detection_info in crops:
                        # Apply transforms to crop
                        input_tensor = transform(crop).unsqueeze(0)  # Add batch dimension
                        input_tensor = input_tensor.to(device)
                        
                        # Perform inference on crop
                        output = model(input_tensor)
                        # Get probabilities
                        probabilities = torch.nn.functional.softmax(output[0], dim=0)
                        # Get top prediction
                        top_prob, top_idx = torch.max(probabilities, 0)
                        predicted_label = labels[top_idx.item()]

                        # Convert to numpy for comparison
                        prob_array = probabilities.cpu().numpy()
                        
                        # Store result with detection index
                        det_idx = detection_info['detection_index']
                        result_key = f"{img_path.name}_det{det_idx}"
                        results[result_key] = (
                            predicted_label,
                            float(top_prob.item()),
                            prob_array,
                        )
                        
                        # Collect CSV data
                        csv_row = {
                            'input_path': str(img_path),
                            'bbox_x_min': detection_info['bbox_x_min'],
                            'bbox_y_min': detection_info['bbox_y_min'],
                            'bbox_x_max': detection_info['bbox_x_max'],
                            'bbox_y_max': detection_info['bbox_y_max'],
                            'megadetector_class': detection_info['md_category_name'],
                            'megadetector_class_id': detection_info['md_category'],
                            'megadetector_confidence': f"{detection_info['md_confidence']:.6f}",
                            'classification_label': predicted_label,
                            'classification_confidence': f"{top_prob.item():.6f}",
                            'classification_probabilities': ','.join([f"{p:.6f}" for p in prob_array]),
                        }
                        csv_rows.append(csv_row)
                        
                        if verbose:
                            logging.info(
                                f"    Detection {det_idx}: {predicted_label} "
                                f"(Confidence: {top_prob.item():.4f}, "
                                f"MD Confidence: {detection_info['md_confidence']:.4f})"
                            )
                else:
                    # Standard inference without MegaDetector
                    # Apply transforms
                    input_tensor = transform(img).unsqueeze(0)  # Add batch dimension
                    input_tensor = input_tensor.to(device)

                    # Perform inference
                    output = model(input_tensor)
                    # Get probabilities
                    probabilities = torch.nn.functional.softmax(output[0], dim=0)
                    # Get top prediction
                    top_prob, top_idx = torch.max(probabilities, 0)
                    predicted_label = labels[top_idx.item()]  # Use the loaded labels list

                    # Convert to numpy for comparison
                    prob_array = probabilities.cpu().numpy()
                    results[img_path.name] = (
                        predicted_label,
                        float(top_prob.item()),
                        prob_array,
                    )
                    
                    # Collect CSV data (no bounding box info)
                    csv_row = {
                        'input_path': str(img_path),
                        'bbox_x_min': '',
                        'bbox_y_min': '',
                        'bbox_x_max': '',
                        'bbox_y_max': '',
                        'megadetector_class': '',
                        'megadetector_class_id': '',
                        'megadetector_confidence': '',
                        'classification_label': predicted_label,
                        'classification_confidence': f"{top_prob.item():.6f}",
                        'classification_probabilities': ','.join([f"{p:.6f}" for p in prob_array]),
                    }
                    csv_rows.append(csv_row)

                    if verbose:
                        logging.info(
                            f"  File: {img_path.name:<30} Predicted: {predicted_label} (Confidence: {top_prob.item():.4f})"
                        )

            except Exception as img_e:
                logging.error(f"  Failed to process image {img_path.name}: {img_e}")
    
    # Write CSV if requested
    if output_csv and csv_rows:
        _write_csv_results(csv_rows, output_csv, labels, verbose)
    
    return results


def _write_csv_results(csv_rows: List[Dict], output_path: Path, labels: List[str], verbose: bool = True):
    """Write inference results to CSV file.
    
    Args:
        csv_rows: List of dictionaries containing result data
        output_path: Path to write CSV file
        labels: List of classification labels (for column headers)
        verbose: If True, log CSV writing progress
    """
    if verbose:
        logging.info(f"Writing results to CSV: {output_path}")
    
    # Build column headers
    fieldnames = [
        'input_path',
        'bbox_x_min',
        'bbox_y_min',
        'bbox_x_max',
        'bbox_y_max',
        'megadetector_class',
        'megadetector_class_id',
        'megadetector_confidence',
        'classification_label',
        'classification_confidence',
    ]
    # Add individual probability columns for each class
    for label in labels:
        fieldnames.append(f'classification_prob_{label}')
    
    # Also include the full probabilities column
    fieldnames.append('classification_probabilities')
    
    try:
        with open(output_path, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            
            # Write rows with individual probability columns
            for row in csv_rows:
                # Parse probabilities from the comma-separated string
                prob_str = row.get('classification_probabilities', '')
                if prob_str:
                    probs = [float(p) for p in prob_str.split(',')]
                    # Add individual probability columns
                    for i, label in enumerate(labels):
                        if i < len(probs):
                            row[f'classification_prob_{label}'] = f"{probs[i]:.6f}"
                        else:
                            row[f'classification_prob_{label}'] = '0.000000'
                else:
                    for label in labels:
                        row[f'classification_prob_{label}'] = '0.000000'
                
                writer.writerow(row)
        
        if verbose:
            logging.info(f"Successfully wrote {len(csv_rows)} rows to {output_path}")
    except Exception as e:
        logging.error(f"Failed to write CSV file: {e}", exc_info=True)


def main():
    parser = argparse.ArgumentParser(
        description="Run inference using a converted PyTorch model (.pt) on a directory of images."
    )
    parser.add_argument(
        "checkpoint",
        type=str,
        help="Path to the converted PyTorch checkpoint file (.pt).",
    )
    parser.add_argument(
        "image_dir",
        type=str,
        help="Path to the directory containing images for inference.",
    )
    parser.add_argument(
        "--variant_override",
        type=str,
        default=None,
        choices=["b0", "b1", "b2", "b3", "s", "m", "l"],
        help="Manually override the EfficientNetV2 variant if needed (e.g., if not stored correctly in checkpoint).",
    )
    parser.add_argument(
        "--use_megadetector",
        action="store_true",
        help="Use MegaDetector to detect bounding boxes and classify each crop separately.",
    )
    parser.add_argument(
        "--megadetector_threshold",
        type=float,
        default=0.2,
        help="Confidence threshold for MegaDetector detections (default: 0.2).",
    )
    parser.add_argument(
        "--megadetector_model",
        type=str,
        default="MDV5A",
        help="MegaDetector model to use (default: MDV5A).",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Optional path to write CSV results file.",
    )
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    image_dir_path = Path(args.image_dir)

    if not checkpoint_path.is_file():
        logging.error(f"Checkpoint file not found: {checkpoint_path}")
        return

    if not image_dir_path.is_dir():
        logging.error(f"Image directory not found: {image_dir_path}")
        return

    # Get image files
    image_files = (
        list(image_dir_path.glob("*.jpg"))
        + list(image_dir_path.glob("*.jpeg"))
        + list(image_dir_path.glob("*.png"))
    )

    if not image_files:
        logging.warning(f"No image files (.jpg, .jpeg, .png) found in {image_dir_path}")
        return

    # Run inference
    output_csv_path = Path(args.output_csv) if args.output_csv else None
    run_torch_inference(
        checkpoint_path,
        image_files,
        args.variant_override,
        verbose=True,
        use_megadetector=args.use_megadetector,
        megadetector_threshold=args.megadetector_threshold,
        megadetector_model=args.megadetector_model,
        output_csv=output_csv_path,
    )


if __name__ == "__main__":
    main()
