import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def run_keras_inference(
    model_path: Path, labels_path: Path, image_files: List[Path], verbose: bool = True
) -> Dict[str, Tuple[str, float, np.ndarray]]:
    """Run inference using Keras model and return results.

    Args:
        model_path: Path to the Keras model file (.keras)
        labels_path: Path to the labels file (.labels.txt)
        image_files: List of image file paths to process
        verbose: If True, log each prediction. If False, only log summary info.

    Returns:
        Dictionary mapping image filename to (predicted_label, confidence, probabilities_array)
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
    def preprocess_image(img_path):
        """Load and preprocess an image for inference.

        Matches the official SpeciesNet preprocessing:
        - Resize to 480x480 without antialiasing
        - Keep values in [0, 1] range (no normalization to [-1, 1])
        """
        img = Image.open(img_path).convert("RGB")
        # Resize to 480x480 with BICUBIC interpolation (matches torchvision F.resize)
        # Note: PIL doesn't have antialias=False option, but BICUBIC matches the official code
        img = img.resize((480, 480), Image.Resampling.BICUBIC)
        # Convert to numpy array and normalize to [0, 1] (no further normalization)
        # This matches the official code: img.arr / 255 in batch_predict
        img_array = np.array(img, dtype=np.float32) / 255.0
        # Add batch dimension: (1, 480, 480, 3)
        img_array = np.expand_dims(img_array, axis=0)
        return img_array

    results = {}
    if verbose:
        logging.info("--- Running Inference on Images ---")

    for img_path in sorted(image_files):
        try:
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

            if verbose:
                logging.info(
                    f"  File: {img_path.name:<30} Predicted: {predicted_label} (Confidence: {top_prob:.4f})"
                )

        except Exception as img_e:
            logging.error(f"  Failed to process image {img_path.name}: {img_e}")

    if verbose:
        logging.info("--- Inference complete ---")

    return results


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
    run_keras_inference(model_path, labels_path, image_files, verbose=True)


if __name__ == "__main__":
    main()
