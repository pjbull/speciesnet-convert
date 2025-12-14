import argparse
import logging
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from speciesnet_convert.inference_keras import run_keras_inference
from speciesnet_convert.inference_torch import run_torch_inference

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def compare_results(
    keras_results: Dict[str, Tuple[str, float, np.ndarray]],
    torch_results: Dict[str, Tuple[str, float, np.ndarray]],
) -> None:
    """Compare results from both models and print metrics."""
    logging.info("--- Comparison Results ---")

    # Get common images
    common_images = set(keras_results.keys()) & set(torch_results.keys())
    keras_only = set(keras_results.keys()) - set(torch_results.keys())
    torch_only = set(torch_results.keys()) - set(keras_results.keys())

    if keras_only:
        logging.warning(f"Images only in Keras results: {len(keras_only)}")
    if torch_only:
        logging.warning(f"Images only in PyTorch results: {len(torch_only)}")

    if not common_images:
        logging.error("No common images found between both inference results!")
        return

    logging.info(f"Comparing {len(common_images)} common images...")

    # Calculate metrics
    agreements = 0
    disagreements = []
    confidence_diffs = []
    top_k_agreements = {1: 0, 3: 0, 5: 0}

    for img_name in sorted(common_images):
        keras_label, keras_conf, keras_probs = keras_results[img_name]
        torch_label, torch_conf, torch_probs = torch_results[img_name]

        # Check if predictions agree
        if keras_label == torch_label:
            agreements += 1
        else:
            disagreements.append(
                {
                    "image": img_name,
                    "keras_label": keras_label,
                    "keras_conf": keras_conf,
                    "torch_label": torch_label,
                    "torch_conf": torch_conf,
                }
            )

        # Confidence difference
        confidence_diffs.append(abs(keras_conf - torch_conf))

        # Top-k agreement
        for k in [1, 3, 5]:
            keras_top_k_indices = set(np.argsort(keras_probs)[-k:][::-1])
            torch_top_k_indices = set(np.argsort(torch_probs)[-k:][::-1])
            if keras_top_k_indices == torch_top_k_indices:
                top_k_agreements[k] += 1

    # Print summary statistics
    agreement_rate = (agreements / len(common_images)) * 100
    logging.info("\n=== Summary Statistics ===")
    logging.info(f"Total images compared: {len(common_images)}")
    logging.info(f"Agreements: {agreements} ({agreement_rate:.2f}%)")
    logging.info(f"Disagreements: {len(disagreements)} ({100 - agreement_rate:.2f}%)")

    if confidence_diffs:
        avg_conf_diff = np.mean(confidence_diffs)
        max_conf_diff = np.max(confidence_diffs)
        logging.info(f"Average confidence difference: {avg_conf_diff:.4f}")
        logging.info(f"Maximum confidence difference: {max_conf_diff:.4f}")

    logging.info("\n=== Top-K Agreement ===")
    for k in [1, 3, 5]:
        rate = (top_k_agreements[k] / len(common_images)) * 100
        logging.info(
            f"Top-{k} agreement: {top_k_agreements[k]}/{len(common_images)} ({rate:.2f}%)"
        )

    # Print disagreements
    if disagreements:
        logging.info(f"\n=== Disagreements ({len(disagreements)} images) ===")
        for d in disagreements[:10]:  # Show first 10 disagreements
            logging.info(
                f"  {d['image']:<30} "
                f"Keras: {d['keras_label']:<20} ({d['keras_conf']:.4f}) | "
                f"PyTorch: {d['torch_label']:<20} ({d['torch_conf']:.4f})"
            )
        if len(disagreements) > 10:
            logging.info(f"  ... and {len(disagreements) - 10} more disagreements")


def main():
    parser = argparse.ArgumentParser(
        description="Compare inference results from Keras and PyTorch models."
    )
    parser.add_argument(
        "keras_model",
        type=str,
        help="Path to the Keras model file (.keras).",
    )
    parser.add_argument(
        "labels_file",
        type=str,
        help="Path to the labels file (.labels.txt).",
    )
    parser.add_argument(
        "torch_checkpoint",
        type=str,
        help="Path to the PyTorch checkpoint file (.pt).",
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
        help="Manually override the EfficientNetV2 variant if needed.",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=None,
        help="Maximum number of images to evaluate. If provided, randomly samples from total images.",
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
        help="Optional base path for CSV results files. Will create separate files with _keras and _torch suffixes.",
    )
    args = parser.parse_args()

    keras_model_path = Path(args.keras_model)
    labels_path = Path(args.labels_file)
    torch_checkpoint_path = Path(args.torch_checkpoint)
    image_dir_path = Path(args.image_dir)

    # Validate paths
    if not keras_model_path.is_file():
        logging.error(f"Keras model file not found: {keras_model_path}")
        return

    if not labels_path.is_file():
        logging.error(f"Labels file not found: {labels_path}")
        return

    if not torch_checkpoint_path.is_file():
        logging.error(f"PyTorch checkpoint file not found: {torch_checkpoint_path}")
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

    # Randomly sample if max_images is specified
    if args.max_images is not None:
        if args.max_images <= 0:
            logging.error("--max_images must be a positive integer")
            return
        total_images = len(image_files)
        if args.max_images < total_images:
            logging.info(
                f"Randomly sampling {args.max_images} images from {total_images} total images"
            )
            image_files = random.sample(image_files, args.max_images)
        else:
            logging.info(
                f"Total images ({total_images}) is less than or equal to max_images ({args.max_images}), using all images"
            )

    logging.info(f"Evaluating on {len(image_files)} images")

    # Prepare CSV output paths if requested
    keras_csv_path = None
    torch_csv_path = None
    if args.output_csv:
        output_csv_base = Path(args.output_csv)
        # Add suffixes before the extension
        if output_csv_base.suffix:
            keras_csv_path = output_csv_base.with_name(
                f"{output_csv_base.stem}_keras{output_csv_base.suffix}"
            )
            torch_csv_path = output_csv_base.with_name(
                f"{output_csv_base.stem}_torch{output_csv_base.suffix}"
            )
        else:
            # No extension, just add suffix
            keras_csv_path = Path(f"{output_csv_base}_keras.csv")
            torch_csv_path = Path(f"{output_csv_base}_torch.csv")

    # Run both inferences
    keras_results = run_keras_inference(
        keras_model_path,
        labels_path,
        image_files,
        verbose=False,
        use_megadetector=args.use_megadetector,
        megadetector_threshold=args.megadetector_threshold,
        megadetector_model=args.megadetector_model,
        output_csv=keras_csv_path,
    )
    torch_results = run_torch_inference(
        torch_checkpoint_path,
        image_files,
        args.variant_override,
        verbose=False,
        use_megadetector=args.use_megadetector,
        megadetector_threshold=args.megadetector_threshold,
        megadetector_model=args.megadetector_model,
        output_csv=torch_csv_path,
    )

    # Compare results
    compare_results(keras_results, torch_results)


if __name__ == "__main__":
    main()
