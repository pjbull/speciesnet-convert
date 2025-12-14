#!/usr/bin/env python
import argparse
import importlib.metadata
import logging
import re
import tarfile
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import tensorflow as tf  # Requires < 2.15 for certain weight loading
import timm
import timm.data
import torch

from speciesnet_convert.inference_torch import run_torch_inference


# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

# --- Configuration ---

# Map: PyTorch key pattern -> { keras_patterns: [list_of_keras_patterns], type: 'conv'|'dwconv'|'bn'|'linear' }
# Patterns use re.match syntax. Placeholders like {k_block}, {pt_suffix} will be substituted.
# Order matters for block matching and pattern specificity. BN params derived implicitly via {pt_suffix}.
# Keras patterns list alternatives (e.g., different naming conventions found in models).
PYTORCH_TO_KERAS_MAP = OrderedDict(
    [
        # Stem
        (
            r"^conv_stem\.weight$",
            {"keras_patterns": ["stem_conv/kernel:0"], "type": "conv"},
        ),
        (
            r"^bn1\.(weight|bias|running_mean|running_var)$",
            {"keras_patterns": ["stem_bn/{pt_suffix}:0"], "type": "bn"},
        ),
        # Blocks
        # Simple Conv Blocks (blocks.0.*) - These come first and use conv (not conv_exp, conv_pw, etc.)
        (
            r"^blocks\.(\d+)\.(\d+)\.conv\.weight$",
            {
                "keras_patterns": ["block{k_block}_project_conv/kernel:0"],
                "type": "conv",
            },
        ),
        # For simple conv blocks, bn1 maps to project_bn (but we need to avoid conflicts with other bn1 patterns)
        # We'll handle this by checking if this is a simple conv block (has conv but not conv_exp, conv_pw, conv_dw)
        # Fused-MBConv (has conv_exp) - Timm uses bn1 after conv_exp, bn2 after optional conv_pwl
        (
            r"^blocks\.(\d+)\.(\d+)\.conv_exp\.weight$",
            {
                "keras_patterns": [
                    "block{k_block}_expand_conv/kernel:0",
                    "block{k_block}_fused_conv/kernel:0",
                ],
                "type": "conv",
            },
        ),
        # Fused-MBConv Projection (conv_pwl) - sometimes Keras uses _project_bn
        (
            r"^blocks\.(\d+)\.(\d+)\.conv_pwl\.weight$",
            {
                "keras_patterns": ["block{k_block}_project_conv/kernel:0"],
                "type": "conv",
            },
        ),
        (
            r"^blocks\.(\d+)\.(\d+)\.bn2\.(weight|bias|running_mean|running_var)$",
            {
                "keras_patterns": ["block{k_block}_project_bn/{pt_suffix}:0"],
                "type": "bn",
            },
        ),  # Use bn2 for fused projection BN
        # MBConv (has conv_dw) - Timm uses bn1 after optional conv_pw, bn2 after conv_dw, bn3 after conv_pwl
        # MBConv Expand (conv_pw)
        (
            r"^blocks\.(\d+)\.(\d+)\.conv_pw\.weight$",
            {"keras_patterns": ["block{k_block}_expand_conv/kernel:0"], "type": "conv"},
        ),
        # MBConv Depthwise (conv_dw) - Keras might use _dwconv2 or _dwconv, _bn suffix after dwconv
        (
            r"^blocks\.(\d+)\.(\d+)\.conv_dw\.weight$",
            {
                "keras_patterns": [
                    "block{k_block}_dwconv2/depthwise_kernel:0",
                    "block{k_block}_dwconv/depthwise_kernel:0",
                ],
                "type": "dwconv",
            },
        ),
        # MBConv Squeeze-Excitation (SE)
        (
            r"^blocks\.(\d+)\.(\d+)\.se\.conv_reduce\.weight$",
            {"keras_patterns": ["block{k_block}_se_reduce/kernel:0"], "type": "conv"},
        ),
        (
            r"^blocks\.(\d+)\.(\d+)\.se\.conv_reduce\.bias$",
            {"keras_patterns": ["block{k_block}_se_reduce/bias:0"], "type": "linear"},
        ),
        (
            r"^blocks\.(\d+)\.(\d+)\.se\.conv_expand\.weight$",
            {"keras_patterns": ["block{k_block}_se_expand/kernel:0"], "type": "conv"},
        ),
        (
            r"^blocks\.(\d+)\.(\d+)\.se\.conv_expand\.bias$",
            {"keras_patterns": ["block{k_block}_se_expand/bias:0"], "type": "linear"},
        ),
        # MBConv Project (conv_pwl) - Keras uses _project_bn
        (
            r"^blocks\.(\d+)\.(\d+)\.conv_pwl\.weight$",
            {
                "keras_patterns": ["block{k_block}_project_conv/kernel:0"],
                "type": "conv",
            },
        ),  # MBConv project conv
        (
            r"^blocks\.(\d+)\.(\d+)\.bn3\.(weight|bias|running_mean|running_var)$",
            {
                "keras_patterns": ["block{k_block}_project_bn/{pt_suffix}:0"],
                "type": "bn",
            },
        ),  # Use bn3 for project BN
        # BN patterns - Must come after conv patterns to check block type
        # Simple conv blocks bn1 (check if block has conv but not conv_exp/conv_pw/conv_dw)
        # This is handled by checking if conv was mapped to project_conv
        # Fused-MBConv bn1 (after conv_exp)
        (
            r"^blocks\.(\d+)\.(\d+)\.bn1\.(weight|bias|running_mean|running_var)$",
            {
                "keras_patterns": [
                    "block{k_block}_expand_bn/{pt_suffix}:0",
                    "block{k_block}_fused_bn/{pt_suffix}:0",
                    "block{k_block}_project_bn/{pt_suffix}:0",
                ],
                "type": "bn",
            },
        ),  # Matches all bn1 - order matters for Keras pattern matching
        # MBConv bn2 (after conv_dw)
        (
            r"^blocks\.(\d+)\.(\d+)\.bn2\.(weight|bias|running_mean|running_var)$",
            {
                "keras_patterns": [
                    "block{k_block}_bn/{pt_suffix}:0",
                    "block{k_block}_project_bn/{pt_suffix}:0",
                ],
                "type": "bn",
            },
        ),  # Matches depthwise BN or fused projection BN
        # Head
        (
            r"^conv_head\.weight$",
            {
                "keras_patterns": ["top_conv/kernel:0", "head_conv/kernel:0"],
                "type": "conv",
            },
        ),
        (
            r"^bn2\.(weight|bias|running_mean|running_var)$",
            {
                "keras_patterns": ["top_bn/{pt_suffix}:0", "head_bn/{pt_suffix}:0"],
                "type": "bn",
            },
        ),  # Timm uses bn2 for head BN
        # Classifier
        (
            r"^classifier\.weight$",
            {
                "keras_patterns": [
                    "dense/kernel:0",
                    "predictions/kernel:0",
                    "SpeciesNet/kernel:0",
                ],
                "type": "linear",
            },
        ),  # Added model name possibility
        (
            r"^classifier\.bias$",
            {
                "keras_patterns": [
                    "dense/bias:0",
                    "predictions/bias:0",
                    "SpeciesNet/bias:0",
                ],
                "type": "linear",
            },
        ),
    ]
)

# Regex patterns for keys to ignore during final verification checks
IGNORED_PYTORCH_KEYS = [r"\.num_batches_tracked$"]
IGNORED_KERAS_KEYS = [
    r"^optimizer/",
    r"^_variables/",
    r"learning_rate",
    r"iteration",
]  # Added iteration


# --- Helper Functions ---


def keras_weight_to_numpy(keras_weight):
    """Converts Keras weight (Tensor/Variable) to NumPy array."""
    if tf.is_tensor(keras_weight):
        return keras_weight.numpy()
    return np.array(keras_weight)


def get_keras_block_name_iterator(keras_weights_dict):
    """Extracts sorted, unique Keras block prefixes (e.g., '1a', '2c') - just the identifier part."""
    prefixes = set()
    for k in keras_weights_dict:
        # Extract potential prefix before the first '/'
        prefix_part = k.split("/")[0]
        # Extract the block identifier part (e.g., block1a -> 1a)
        match = re.match(r"block(\d+[a-z]+)", prefix_part)
        if match:
            prefixes.add(
                match.group(1)
            )  # Extract just the identifier part (1a, not block1a)
    if not prefixes:
        logging.warning(
            "Could not find any Keras layer names matching 'block<N><letter>'. Block mapping may fail."
        )
    logging.info(
        f"Found {len(prefixes)} potential Keras block prefixes like: {sorted(list(prefixes))[:10]}"
    )
    return iter(sorted(list(prefixes)))


def map_bn_suffixes(pt_suffix):
    """Maps PyTorch BN suffix to Keras suffix (without :0 suffix)."""
    # Keras: gamma, beta, moving_mean, moving_variance
    # PyTorch: weight, bias, running_mean, running_var
    return {
        "weight": "gamma",
        "bias": "beta",
        "running_mean": "moving_mean",
        "running_var": "moving_variance",
    }.get(pt_suffix)  # Return None if suffix is unexpected


# --- Core Conversion Function ---


def convert_weights(keras_weights_dict, pytorch_model_state_dict):
    """
    Converts weights based on the centralized PYTORCH_TO_KERAS_MAP.
    Returns: (new_state_dict, mapped_keras_keys, unmapped_pytorch_keys)
    """
    logging.info("Starting weight conversion using centralized map...")
    new_state_dict = OrderedDict()
    mapped_keras_keys = set()
    unmapped_pytorch_keys = set(pytorch_model_state_dict.keys())
    keras_block_name_iter = get_keras_block_name_iterator(keras_weights_dict)
    current_keras_block_info = {
        "name": None,
        "pt_indices": (-1, -1),
    }  # Track current block

    for pt_key in pytorch_model_state_dict.keys():
        # Skip ignored PyTorch keys early
        if any(re.search(pattern, pt_key) for pattern in IGNORED_PYTORCH_KEYS):
            logging.debug(f"Explicitly ignoring PyTorch key: {pt_key}")
            unmapped_pytorch_keys.discard(pt_key)
            continue

        mapped = False
        for pt_pattern, map_rule in PYTORCH_TO_KERAS_MAP.items():
            match = re.match(pt_pattern, pt_key)
            if match:
                keras_key_options = map_rule["keras_patterns"]
                map_type = map_rule["type"]
                pt_groups = (
                    match.groups()
                )  # Capture groups like stage/block index or bn suffix

                # --- Substitution Logic ---
                k_block_name = None
                keras_suffix_for_sub = None  # Used for BN suffix substitution

                # Check if this rule involves blocks
                needs_block_name = any("{k_block}" in p for p in keras_key_options)
                if needs_block_name:
                    try:
                        # Indices should be the first two groups if block pattern matched
                        pt_indices = (int(pt_groups[0]), int(pt_groups[1]))
                    except (IndexError, ValueError):
                        logging.error(
                            f"Could not extract Pt block indices for key {pt_key} matching pattern {pt_pattern}. Skipping."
                        )
                        continue  # Skip this rule for this key

                    # If this pt_key belongs to a NEW block compared to the last one mapped
                    if current_keras_block_info["pt_indices"] != pt_indices:
                        try:
                            current_keras_block_info["name"] = next(
                                keras_block_name_iter
                            )
                            current_keras_block_info["pt_indices"] = pt_indices
                            logging.debug(
                                f"Advanced to Keras block: {current_keras_block_info['name']} for PyTorch indices {pt_indices}"
                            )
                        except StopIteration:
                            logging.error(
                                "Ran out of deduced Keras block names while iterating PyTorch blocks."
                            )
                            # Continue processing pt_key, but block mapping will likely fail for remaining blocks
                            current_keras_block_info["name"] = None  # Mark as unusable
                        except Exception as e:
                            logging.error(f"Error advancing Keras block iterator: {e}")
                            current_keras_block_info["name"] = None

                    k_block_name = current_keras_block_info["name"]
                    if k_block_name is None:
                        logging.debug(
                            f"No valid Keras block name available for {pt_key}. Skipping block rule."
                        )
                        continue  # Skip this block rule attempt

                # Check if this rule involves BN parameter mapping via suffix
                needs_bn_suffix = any("{pt_suffix}" in p for p in keras_key_options)
                if needs_bn_suffix:
                    try:
                        # BN suffix is usually the last matched group
                        pt_bn_suffix = pt_groups[-1]
                        keras_suffix_for_sub = map_bn_suffixes(pt_bn_suffix)
                        if keras_suffix_for_sub is None:
                            logging.warning(
                                f"Unrecognized PyTorch BN suffix '{pt_bn_suffix}' in key {pt_key}. Skipping BN rule."
                            )
                            continue  # Skip this BN rule attempt
                    except IndexError:
                        logging.error(
                            f"Could not extract BN suffix for key {pt_key} matching pattern {pt_pattern}. Skipping."
                        )
                        continue  # Skip this rule attempt
                # --- End Substitution Logic ---

                # Try mapping using the Keras patterns for this rule
                # For bn1/bn2 patterns, try to determine block type and prioritize correct pattern
                patterns_to_try = keras_key_options
                if (
                    needs_block_name
                    and ("bn1" in pt_key or "bn2" in pt_key)
                    and len(keras_key_options) > 1
                ):
                    # Check if this block has expand_conv (Fused-MBConv or MBConv) vs just project_conv (simple conv)
                    expand_conv_key = f"block{k_block_name}_expand_conv/kernel:0"
                    has_expand = expand_conv_key in keras_weights_dict

                    if "bn1" in pt_key:
                        # For bn1: simple conv blocks use project_bn, others use expand_bn/fused_bn
                        if not has_expand:
                            # Simple conv block - prioritize project_bn
                            patterns_to_try = [
                                p for p in keras_key_options if "project_bn" in p
                            ] + [p for p in keras_key_options if "project_bn" not in p]
                    elif "bn2" in pt_key:
                        # For bn2: Fused-MBConv uses project_bn (after conv_pwl), MBConv uses _bn (after conv_dw)
                        # Check if this is Fused-MBConv by looking for conv_pwl (projection conv)
                        # If conv_exp exists but no conv_dw, it's likely Fused-MBConv
                        dwconv_key = f"block{k_block_name}_dwconv/depthwise_kernel:0"
                        dwconv2_key = f"block{k_block_name}_dwconv2/depthwise_kernel:0"
                        has_dwconv = (
                            dwconv_key in keras_weights_dict
                            or dwconv2_key in keras_weights_dict
                        )

                        if has_expand and not has_dwconv:
                            # Fused-MBConv - prioritize project_bn
                            patterns_to_try = [
                                p for p in keras_key_options if "project_bn" in p
                            ] + [p for p in keras_key_options if "project_bn" not in p]
                        elif has_dwconv:
                            # MBConv - prioritize _bn (depthwise BN)
                            patterns_to_try = [
                                p
                                for p in keras_key_options
                                if "_bn/" in p and "project_bn" not in p
                            ] + [p for p in keras_key_options if "project_bn" in p]

                for k_pattern in patterns_to_try:
                    try:
                        # Substitute placeholders if they exist
                        k_key_attempt = k_pattern.format(
                            k_block=k_block_name,  # Will be None if not a block rule
                            pt_suffix=keras_suffix_for_sub,  # Will be None if not a BN rule
                        )
                    except KeyError as e:
                        logging.error(
                            f"Placeholder error in Keras pattern '{k_pattern}' for Pt key {pt_key}: Missing {e}. Skipping pattern."
                        )
                        continue

                    if k_key_attempt in keras_weights_dict:
                        logging.debug(
                            f"Mapping {pt_key} <- {k_key_attempt} (type: {map_type})"
                        )
                        keras_weight_np = keras_weights_dict[k_key_attempt]

                        # Apply transpose based on type
                        try:
                            if map_type == "conv":
                                keras_weight_np = keras_weight_np.transpose(3, 2, 0, 1)
                            elif map_type == "dwconv":
                                keras_weight_np = keras_weight_np.transpose(2, 3, 0, 1)
                            elif (
                                map_type == "linear"
                                and keras_weight_np.ndim == 2
                                and "weight" in pt_key
                            ):
                                # Only transpose Dense/Linear kernel (rank 2), not bias (rank 1)
                                keras_weight_np = keras_weight_np.transpose(1, 0)
                            # BN ('bn') and linear bias don't need transpose

                            # Convert to tensor and assign
                            new_state_dict[pt_key] = torch.from_numpy(
                                keras_weight_np.copy()
                            )  # Use copy for safety
                            mapped_keras_keys.add(k_key_attempt)
                            unmapped_pytorch_keys.discard(pt_key)
                            mapped = True
                            break  # Stop trying Keras patterns for this rule

                        except Exception as e:
                            logging.error(
                                f"Error processing/transposing Keras weight {k_key_attempt} for PyTorch key {pt_key}: {e}"
                            )
                            # Continue to next Keras pattern option if available

                if mapped:
                    break  # Stop trying other rules for this pt_key

        if not mapped and pt_key not in IGNORED_PYTORCH_KEYS:
            # This key was not ignored and couldn't be mapped by any rule
            logging.debug(
                f"PyTorch key '{pt_key}' was not mapped by any rule and is not explicitly ignored."
            )
            # It remains in unmapped_pytorch_keys for the final summary

    logging.info("Weight conversion finished.")
    # Sanity check block mapping
    try:
        next(keras_block_name_iter)
        logging.warning(
            "Ended conversion with unused Keras block names - mapping might be incomplete or PyTorch model smaller?"
        )
    except StopIteration:
        logging.debug("All deduced Keras block names were consumed during mapping.")
    except Exception as e:
        logging.error(f"Error during final check of Keras block iterator: {e}")

    return new_state_dict, mapped_keras_keys, unmapped_pytorch_keys


# --- Model Loading Functions ---


def load_keras_efficientnetv2_weights(weights_path):
    """Loads Keras model just for weight extraction."""
    logging.info(f"Loading Keras model from {weights_path} to extract weights...")
    try:
        # Try newer import first
        from tensorflow.keras.models import load_model
    except ImportError:
        from keras.models import load_model

    try:
        # Suppress TF warnings during loading if possible (depends on TF version)
        # tf.get_logger().setLevel('ERROR') # Use with caution
        keras_model = load_model(weights_path)
        # tf.get_logger().setLevel(logging.INFO) # Restore level
        logging.info(f"Successfully loaded Keras model structure from {weights_path}")
        keras_model.summary(print_fn=logging.debug)  # Log summary at debug level

        keras_weights_dict = {}

        def extract_weights_recursively(layer):
            if hasattr(layer, "layers"):
                for sub_layer in layer.layers:
                    extract_weights_recursively(sub_layer)
            for weight in layer.weights:
                w_name = weight.name
                if w_name not in keras_weights_dict:
                    keras_weights_dict[w_name] = keras_weight_to_numpy(weight)
                else:
                    logging.debug(
                        f"Duplicate Keras weight name {w_name} found, skipping."
                    )

        extract_weights_recursively(keras_model)
        logging.info(f"Extracted {len(keras_weights_dict)} Keras weights.")
        input_shape = keras_model.input_shape
        del keras_model  # Free memory
        return keras_weights_dict, input_shape

    except Exception as e:
        # tf.get_logger().setLevel(logging.INFO) # Restore level
        logging.error(
            f"Failed to load Keras model or extract weights from {weights_path}: {e}",
            exc_info=True,
        )
        raise


def create_timm_efficientnetv2(variant, pretrained, num_classes):
    """Creates the PyTorch timm model."""
    timm_name_map = {
        "b0": "tf_efficientnetv2_b0",
        "b1": "tf_efficientnetv2_b1",
        "b2": "tf_efficientnetv2_b2",
        "b3": "tf_efficientnetv2_b3",
        "s": "tf_efficientnetv2_s",
        "m": "tf_efficientnetv2_m",
        "l": "tf_efficientnetv2_l",
    }
    if variant not in timm_name_map:
        raise ValueError(
            f"Unsupported variant {variant}. Supported: {list(timm_name_map.keys())}"
        )

    timm_model_name = timm_name_map[variant]
    logging.info(
        f"Creating timm model {timm_model_name} (pretrained={pretrained}, num_classes={num_classes})."
    )
    try:
        model = timm.create_model(
            timm_model_name, pretrained=pretrained, num_classes=num_classes
        )
        # logging.debug(model) # Print model structure if debugging
        return model
    except Exception as e:
        logging.error(
            f"Failed to create timm model '{timm_model_name}': {e}", exc_info=True
        )
        raise


# --- Main Execution Logic ---


def main():
    parser = argparse.ArgumentParser(
        description="Convert Keras EfficientNetV2 weights (.keras, .h5, or SavedModel dir) to timm PyTorch .pt format. "
        "Supports archived weights and optional inference testing.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "input_path",
        type=str,
        help="Path to the Keras weights (.keras, .h5, SavedModel dir) OR a .tar.gz archive containing weights and labels.txt.",
    )
    parser.add_argument(
        "--labels_path",
        type=str,
        default=None,
        help="Path to the labels.txt file. Required if input_path is not a .tar.gz archive.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        required=True,  # Make variant required as it's crucial
        choices=["b0", "b1", "b2", "b3", "s", "m", "l"],
        help="Which EfficientNetV2 variant (e.g., 'm', 'b0'). Must match the Keras model.",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default=None,
        help="Path to save the resulting PyTorch weights (.pt). Defaults to a name based on the input path.",
    )
    parser.add_argument(
        "--test_images",
        type=str,
        default=None,
        help="Optional path to a directory containing images to test the converted model.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging for detailed mapping information.",
    )
    parser.add_argument(
        "--no-zamba-compatible",
        action="store_true",
        help="Do not add additional hparam data for zamba-compatible naming conventions.",
    )
    parser.add_argument(
        "--use_megadetector",
        action="store_true",
        help="Use MegaDetector to detect bounding boxes and classify each crop separately during testing.",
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
        help="Optional path to write CSV results file when testing.",
    )
    args = parser.parse_args()

    # --- Setup ---
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logging.debug("Debug logging enabled.")

    input_path = Path(args.input_path)
    weights_path_to_load = None
    labels_path_to_load = args.labels_path
    source_archive_name = None
    class_map_path_in_hparams = None
    temp_dir_obj = None  # To manage temp directory lifecycle

    # --- Input Handling ---
    try:
        # Determine input type
        if input_path.is_file() and args.input_path.lower().endswith(".tar.gz"):
            logging.info(f"Input is a tar.gz archive: {input_path.name}")
            source_archive_name = input_path.name
            if args.labels_path is not None:
                logging.warning(
                    "Ignoring --labels_path because input is a .tar.gz archive (expecting labels inside)."
                )
                labels_path_to_load = None  # Will search inside archive

            # Create temp dir for extraction
            temp_dir_obj = tempfile.TemporaryDirectory()
            temp_dir_path = Path(temp_dir_obj.name)
            logging.info(f"Extracting archive to {temp_dir_path}...")
            with tarfile.open(args.input_path, "r:gz") as tar:
                tar.extractall(temp_dir_path)
            logging.info("Archive extracted.")

            # Find weights and labels within extracted archive
            # Look for SavedModel first, then .keras, then .h5
            saved_model_dirs = list(temp_dir_path.glob("**/saved_model.pb"))
            if saved_model_dirs:
                weights_path_to_load = saved_model_dirs[
                    0
                ].parent  # Dir containing saved_model.pb
                logging.info(
                    f"Found SavedModel directory in archive: {weights_path_to_load.relative_to(temp_dir_path)}"
                )
            else:
                weights_patterns = ["**/*.keras", "**/*.h5"]
                possible_weights_files = []
                for pattern in weights_patterns:
                    possible_weights_files.extend(list(temp_dir_path.glob(pattern)))
                if possible_weights_files:
                    weights_path_to_load = possible_weights_files[0]  # Use first found
                    if len(possible_weights_files) > 1:
                        logging.warning(
                            f"Multiple weights files found: {[p.name for p in possible_weights_files]}. Using: {weights_path_to_load.name}"
                        )
                    logging.info(
                        f"Found weights file in archive: {weights_path_to_load.relative_to(temp_dir_path)}"
                    )
                else:
                    raise FileNotFoundError(
                        "No weights file (.keras, .h5) or SavedModel directory found within the archive."
                    )

            # Find labels file (.txt)
            possible_labels_files = list(temp_dir_path.glob("**/*.txt"))
            if not possible_labels_files:
                raise FileNotFoundError("No .txt labels file found in the archive.")
            elif len(possible_labels_files) == 1:
                labels_path_to_load = possible_labels_files[0]
            else:  # Multiple .txt files, try preferred names
                logging.warning(
                    f"Multiple .txt files found: {[p.name for p in possible_labels_files]}. Searching for preferred names..."
                )
                preferred_names = ["labels.txt", "classes.txt", "label_map.txt"]
                found_preferred = False
                for name in preferred_names:
                    preferred_paths = list(temp_dir_path.glob(f"**/{name}"))
                    if preferred_paths:
                        labels_path_to_load = preferred_paths[0]
                        found_preferred = True
                        break
                if not found_preferred:
                    labels_path_to_load = possible_labels_files[
                        0
                    ]  # Fallback to first found
                    logging.warning(
                        f"Could not find a preferred label file name. Using: {labels_path_to_load.name}"
                    )
            logging.info(
                f"Using labels file from archive: {labels_path_to_load.relative_to(temp_dir_path)}"
            )
            class_map_path_in_hparams = str(
                labels_path_to_load.relative_to(temp_dir_path)
            )  # Store relative path

        elif input_path.is_file() and (input_path.suffix.lower() in [".keras", ".h5"]):
            logging.info(f"Input is a direct weights file: {input_path.name}")
            weights_path_to_load = input_path
            if labels_path_to_load is None:
                raise ValueError(
                    "--labels_path is required when input_path is not a .tar.gz archive."
                )
            labels_path_to_load = Path(labels_path_to_load)
            if not labels_path_to_load.is_file():
                raise FileNotFoundError(
                    f"Provided --labels_path file not found: {labels_path_to_load}"
                )

        elif input_path.is_dir():
            # Check if it looks like a SavedModel directory
            if (input_path / "saved_model.pb").exists() or (
                input_path / "variables"
            ).is_dir():
                logging.info(f"Input is a SavedModel directory: {input_path}")
                weights_path_to_load = input_path
                if labels_path_to_load is None:
                    raise ValueError(
                        "--labels_path is required when input_path is not a .tar.gz archive."
                    )
                labels_path_to_load = Path(labels_path_to_load)
                if not labels_path_to_load.is_file():
                    raise FileNotFoundError(
                        f"Provided --labels_path file not found: {labels_path_to_load}"
                    )
            else:
                raise FileNotFoundError(
                    f"Input directory '{input_path}' does not appear to be a SavedModel directory."
                )
        else:
            raise FileNotFoundError(
                f"Input path '{args.input_path}' is not a valid .tar.gz, .keras/.h5 file, or SavedModel directory."
            )

        # Set default save path if needed
        save_path = args.save_path
        if save_path is None:
            save_stem =  f"{Path(weights_path_to_load).stem}__convert_v{importlib.metadata.version('speciesnet-convert')}"
            save_path = str(input_path.parent / (save_stem + ".pt"))
            logging.info(f"Output path not specified, defaulting to: {save_path}")
        save_path = Path(save_path)

        save_path.parent.mkdir(
            parents=True, exist_ok=True
        )  # Ensure output directory exists

        # --- Core Process ---
        # 1. Read Labels
        logging.info(f"Reading labels from {labels_path_to_load.name}...")
        labels = labels_path_to_load.read_text().splitlines()
        labels = [label for label in labels if label.strip()]
        num_classes = len(labels)
        if num_classes == 0:
            raise ValueError(
                f"Labels file {labels_path_to_load.name} is empty or invalid."
            )
        logging.info(f"Found {num_classes} labels.")

        # 2. Load Keras Weights
        keras_weights_dict, keras_input_shape = load_keras_efficientnetv2_weights(
            weights_path_to_load
        )

        # 3. Create PyTorch Model
        pytorch_model = create_timm_efficientnetv2(
            args.variant, pretrained=False, num_classes=num_classes
        )

        # 4. Convert Weights
        converted_state_dict, mapped_k, unmapped_p = convert_weights(
            keras_weights_dict, pytorch_model.state_dict()
        )

        # 5. Prepare Final Dict
        # Infer input size - prioritize Keras model input size
        input_size = None
        try:
            # Try to get input size from Keras model first (most accurate)
            if keras_input_shape and len(keras_input_shape) >= 3:
                # Keras input shape is (None, H, W, C) or (H, W, C)
                if len(keras_input_shape) == 4:
                    input_size = (keras_input_shape[1], keras_input_shape[2])  # (H, W)
                else:
                    input_size = (keras_input_shape[0], keras_input_shape[1])  # (H, W)
                logging.info(f"Inferred input size from Keras model: {input_size}")
        except Exception as e_keras:
            logging.warning(
                f"Could not get input size from Keras model: {e_keras}. Trying timm config..."
            )

        # Fallback to timm config if Keras size not available
        if input_size is None:
            try:
                data_config = timm.data.resolve_data_config({}, model=pytorch_model)
                input_size = data_config["input_size"][1:]  # Get (height, width)
                logging.info(f"Inferred input size from timm config: {input_size}")
            except Exception as e_timm:
                logging.warning(
                    f"Could not get input size from timm config: {e_timm}. Setting to None."
                )

        final_dict_to_save = {
            "state_dict": converted_state_dict,
            "hyper_parameters": {
                "variant": args.variant,
                "timm_name": pytorch_model.default_cfg.get(
                    "architecture", f"tf_efficientnetv2_{args.variant}"
                ),
                "num_classes": num_classes,
                "labels": labels,
                "class_map": {
                    str(i): label for i, label in enumerate(labels)
                },  # Add class map dict
                "input_size": tuple(input_size) if input_size else None,
                "image_size": tuple(input_size)
                if input_size
                else None,  # Often same as input_size
                "source_archive": source_archive_name,
                "source_weights_path_in_archive": str(
                    weights_path_to_load.relative_to(temp_dir_path)
                )
                if temp_dir_obj
                else None,
                "source_labels_path_in_archive": class_map_path_in_hparams,
                "original_input_path": args.input_path,
                "original_labels_path": args.labels_path,
            },
        }

        if not args.no_zamba_compatible:
            logging.info("Adding zamba-compatible hparams")
            final_dict_to_save["hyper_parameters"].update({
                "zamba_compatible": True,
                "species": labels,
                "model_class": "ImageClassifierModule",
                "model_name": f"tf_efficientnetv2_{args.variant}",
                "num_classes": num_classes,
                "zamba_model": "speciesnet",
            })

            final_dict_to_save.update({
                "pytorch-lightning_version": "2.5.5",  # fake with a recent version; not actually used by zamba
            })

        # 6. Verification Logging
        logging.info("--- Conversion Summary ---")
        unexpected_unmapped_pt = {
            k
            for k in unmapped_p
            if not any(re.search(pattern, k) for pattern in IGNORED_PYTORCH_KEYS)
        }
        unused_k = set(keras_weights_dict.keys()) - mapped_k
        unexpected_unused_k = {
            k
            for k in unused_k
            if not any(re.search(pattern, k) for pattern in IGNORED_KERAS_KEYS)
        }

        if unexpected_unmapped_pt:
            logging.warning(
                f"{len(unexpected_unmapped_pt)} PyTorch parameters UNEXPECTEDLY not mapped:"
            )
            sorted_keys = sorted(list(unexpected_unmapped_pt))
            for i, k in enumerate(sorted_keys):
                if i < 20:
                    logging.warning(
                        f"  - {k} (Shape: {pytorch_model.state_dict()[k].shape})"
                    )
                elif i == 20:
                    logging.warning(f"  - ... (and {len(sorted_keys) - 20} more)")
        else:
            logging.info("All expected PyTorch parameters mapped.")

        if unexpected_unused_k:
            logging.warning(
                f"{len(unexpected_unused_k)} Keras weights UNEXPECTEDLY not used:"
            )
            sorted_keys = sorted(list(unexpected_unused_k))
            for i, k in enumerate(sorted_keys):
                if i < 20:
                    logging.warning(f"  - {k} (Shape: {keras_weights_dict[k].shape})")
                elif i == 20:
                    logging.warning(f"  - ... (and {len(sorted_keys) - 20} more)")
        else:
            logging.info("All relevant Keras weights used or explicitly ignored.")

        # Strict load check
        logging.info("Attempting strict load for final verification...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pytorch_model.to(device)  # Move model to device before loading
        pytorch_model.load_state_dict(converted_state_dict, strict=True)
        logging.info("Strict load successful.")

        # 7. Save Model
        logging.info(f"Saving converted model to {save_path}")
        torch.save(final_dict_to_save, save_path)
        logging.info("Model saved successfully.")

        # 8. Optional Testing
        if args.test_images:
            test_images_dir = Path(args.test_images)
            logging.info(f"Running inference test on images in {test_images_dir}")
            # Get image files
            image_files = (
                list(test_images_dir.glob("*.jpg"))
                + list(test_images_dir.glob("*.jpeg"))
                + list(test_images_dir.glob("*.png"))
            )
            if image_files:
                output_csv_path = Path(args.output_csv) if args.output_csv else None
                run_torch_inference(
                    save_path,
                    image_files,
                    args.variant,
                    verbose=True,
                    use_megadetector=args.use_megadetector,
                    megadetector_threshold=args.megadetector_threshold,
                    megadetector_model=args.megadetector_model,
                    output_csv=output_csv_path,
                )
            else:
                logging.warning(
                    f"No image files (.jpg, .jpeg, .png) found in {test_images_dir}"
                )

        logging.info("Conversion process finished successfully.")

    except Exception as e:
        logging.error(f"Conversion process failed: {e}", exc_info=True)
        # Exit with non-zero status code on failure
        import sys

        sys.exit(1)

    finally:
        # --- Cleanup ---
        if temp_dir_obj:
            logging.debug(f"Cleaning up temporary directory: {temp_dir_obj.name}")
            temp_dir_obj.cleanup()


if __name__ == "__main__":
    main()
