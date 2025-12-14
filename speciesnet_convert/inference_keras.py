import argparse
import csv
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import tensorflow as tf
from PIL import Image

from speciesnet_convert.megadetector_utils import load_megadetector, get_detection_crops

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def run_keras_inference(
    model_path: Path,
    labels_path: Path,
    image_files: List[Path],
    verbose: bool = True,
    use_megadetector: bool = False,
    megadetector_threshold: float = 0.2,
    megadetector_model: str = "MDV5A",
    output_csv: Optional[Path] = None,
) -> Dict[str, Tuple[str, float, np.ndarray]]:
    """Run inference using Keras model and return results.

    Args:
        model_path: Path to the Keras model file (.keras)
        labels_path: Path to the labels file (.labels.txt)
        image_files: List of image file paths to process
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
        logging.info(f"Loading Keras model from: {model_path}")
    try:
        model = tf.keras.models.load_model(model_path)
    except Exception as e:
        logging.error(f"Failed to load Keras model: {e}", exc_info=True)
        return {}

    num_classes = model.output_shape[-1]
    if verbose:
        logging.info(f"Model loaded. Number of classes: {num_classes}")

    # Load labels
    if verbose:
        logging.info(f"Loading labels from: {labels_path}")
    try:
        with open(labels_path, "r") as f:
            labels = [line.strip() for line in f.readlines() if line.strip()]
    except Exception as e:
        logging.error(f"Failed to load labels file: {e}", exc_info=True)
        return {}

    if len(labels) != num_classes:
        logging.error(
            f"Number of labels ({len(labels)}) doesn't match model output classes ({num_classes})."
        )
        return {}

    if verbose:
        logging.info(f"Loaded {len(labels)} labels.")

    # Preprocessing function - matches official SpeciesNet preprocessing
    def preprocess_image(img_input):
        """Load and preprocess an image for inference.

        Matches the official SpeciesNet preprocessing:
        - Resize to 480x480
        - Keep values in [0, 1] range (no normalization to [-1, 1])
        
        Args:
            img_input: Either a Path to an image file or a PIL Image object
        """
        if isinstance(img_input, Path):
            img = Image.open(img_input).convert("RGB")
        else:
            # Assume it's already a PIL Image
            img = img_input.convert("RGB")
        
        # Resize to 480x480 with BICUBIC interpolation (matches torchvision F.resize)
        # Note: PIL doesn't have antialias=False option, but BICUBIC matches the official code
        img = img.resize((480, 480), Image.Resampling.BICUBIC)
        # Convert to numpy array and normalize to [0, 1] (no further normalization)
        # This matches the official code: img.arr / 255 in batch_predict
        img_array = np.array(img, dtype=np.float32) / 255.0
        # Add batch dimension: (1, 480, 480, 3)
        img_array = np.expand_dims(img_array, axis=0)
        return img_array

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

    for img_path in sorted(image_files):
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
                    # Preprocess crop
                    input_array = preprocess_image(crop)
                    
                    # Perform inference on crop
                    predictions = model.predict(input_array, verbose=0)
                    # Get probabilities (assuming the model outputs logits, apply softmax)
                    probabilities = tf.nn.softmax(predictions[0]).numpy()
                    
                    # Get top prediction
                    top_idx = np.argmax(probabilities)
                    top_prob = probabilities[top_idx]
                    predicted_label = labels[top_idx]
                    
                    # Store result with detection index
                    det_idx = detection_info['detection_index']
                    result_key = f"{img_path.name}_det{det_idx}"
                    results[result_key] = (predicted_label, float(top_prob), probabilities)
                    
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
                        'classification_confidence': f"{top_prob:.6f}",
                        'classification_probabilities': ','.join([f"{p:.6f}" for p in probabilities]),
                    }
                    csv_rows.append(csv_row)
                    
                    if verbose:
                        logging.info(
                            f"    Detection {det_idx}: {predicted_label} "
                            f"(Confidence: {top_prob:.4f}, "
                            f"MD Confidence: {detection_info['md_confidence']:.4f})"
                        )
            else:
                # Standard inference without MegaDetector
                # Preprocess image
                input_array = preprocess_image(img_path)

                # Perform inference
                predictions = model.predict(input_array, verbose=0)
                # Get probabilities (assuming the model outputs logits, apply softmax)
                probabilities = tf.nn.softmax(predictions[0]).numpy()

                # Get top prediction
                top_idx = np.argmax(probabilities)
                top_prob = probabilities[top_idx]
                predicted_label = labels[top_idx]

                results[img_path.name] = (predicted_label, float(top_prob), probabilities)
                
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
                    'classification_confidence': f"{top_prob:.6f}",
                    'classification_probabilities': ','.join([f"{p:.6f}" for p in probabilities]),
                }
                csv_rows.append(csv_row)

                if verbose:
                    logging.info(
                        f"  File: {img_path.name:<30} Predicted: {predicted_label} (Confidence: {top_prob:.4f})"
                    )

        except Exception as img_e:
            logging.error(f"  Failed to process image {img_path.name}: {img_e}")
    
    # Write CSV if requested
    if output_csv and csv_rows:
        _write_csv_results(csv_rows, output_csv, labels, verbose)
    
    if verbose:
        logging.info("--- Inference complete ---")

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
        description="Run inference using a Keras model (.keras) on a directory of images."
    )
    parser.add_argument(
        "model_path",
        type=str,
        help="Path to the Keras model file (.keras).",
    )
    parser.add_argument(
        "labels_path",
        type=str,
        help="Path to the labels file (.labels.txt).",
    )
    parser.add_argument(
        "image_dir",
        type=str,
        help="Path to the directory containing images for inference.",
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

    model_path = Path(args.model_path)
    labels_path = Path(args.labels_path)
    image_dir_path = Path(args.image_dir)

    if not model_path.is_file():
        logging.error(f"Model file not found: {model_path}")
        return

    if not labels_path.is_file():
        logging.error(f"Labels file not found: {labels_path}")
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
    run_keras_inference(
        model_path,
        labels_path,
        image_files,
        verbose=True,
        use_megadetector=args.use_megadetector,
        megadetector_threshold=args.megadetector_threshold,
        megadetector_model=args.megadetector_model,
        output_csv=output_csv_path,
    )


if __name__ == "__main__":
    main()
