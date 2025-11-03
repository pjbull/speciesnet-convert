import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import timm
import timm.data
import torch
import torchvision.transforms as transforms
from PIL import Image

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def run_torch_inference(
    checkpoint_path: Path,
    image_files: List[Path],
    variant_override: str = None,
    verbose: bool = True,
) -> Dict[str, Tuple[str, float, np.ndarray]]:
    """Run inference using PyTorch model and return results.

    Args:
        checkpoint_path: Path to the PyTorch checkpoint file (.pth)
        image_files: List of image file paths to process
        variant_override: Optional override for EfficientNetV2 variant
        verbose: If True, log each prediction. If False, only log summary info.

    Returns:
        Dictionary mapping image filename to (predicted_label, confidence, probabilities_array)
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
                    antialias=False,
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

    results = {}
    if verbose:
        logging.info("--- Running Inference on Images ---")

    with torch.no_grad():  # Disable gradient calculations
        for img_path in sorted(image_files):  # Sort for consistent order
            try:
                img = Image.open(img_path).convert("RGB")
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

                if verbose:
                    logging.info(
                        f"  File: {img_path.name:<30} Predicted: {predicted_label} (Confidence: {top_prob.item():.4f})"
                    )

            except Exception as img_e:
                logging.error(f"  Failed to process image {img_path.name}: {img_e}")

    if verbose:
        logging.info("--- Inference complete ---")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Run inference using a converted PyTorch model (.pth) on a directory of images."
    )
    parser.add_argument(
        "checkpoint",
        type=str,
        help="Path to the converted PyTorch checkpoint file (.pth).",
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
    run_torch_inference(
        checkpoint_path, image_files, args.variant_override, verbose=True
    )


if __name__ == "__main__":
    main()
