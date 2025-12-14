# SpeciesNet Convert

Convert Keras SpeciesNet models to PyTorch (timm-compatible) format for fine-tuning and inference.

This tool converts SpeciesNet models from TensorFlow/Keras format (`.keras` files) to PyTorch format (`.pt` checkpoints) that are compatible with the `timm` library. It also provides utilities for running inference, evaluating model conversions, and fine-tuning models on custom datasets.

**Warning: Heavily vibe-coded. Use as-is for experimenting with timm-compatible speciesnet models.**

**Note: This only converts and makes tunable the model for cropped images. Nothing in this codebase actually crops images. You will want to use megadetector for that.**

## Prerequsites

 - uv (recommended) or other Python environment manager


## Quick Start

See the [Makefile](./Makefile) for the full list of commands. They will run through the process of downloading the initial keras weights, converting those weights to timm-compatible weights, evaluating the converted weights by running inference on the original and converted weights and comparing results, tuning the timm weights on new images + labels, and then using the tuned model to run inference on new images.

```bash
make download_speciesnet
make convert
make evaluate
make tune
make infer_tuned
```

You will want to edit these path variables at the [top of the file](/Makefile#L3-L10) to point to your datasets if you want to use the `make` commands.

```bash
# images for testing and comparing outputs after conversion
TEST_IMAGE_DIR=~/code/zamba-wildlabs/test_cache

# data for fine-tuning
FINE_TUNE_TRAIN_CSV=~/code/zamba-web/backend/test_assets/ena24_bear_crow.csv
FINE_TUNE_VAL_CSV=~/code/zamba-web/backend/test_assets/ena24_bear_crow.csv
FINE_TUNE_IMAGE_ROOT=~/code/zamba-web/backend/test_assets/ena24_bear_crow
FINE_TUNE_OUTPUT_PATH=bear-crow-model.pth
```



## Setup UV Environment

This project uses [uv](https://github.com/astral-sh/uv) for dependency management. To set up the environment:

1. **Install uv** (if not already installed):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Install dependencies**:
   ```bash
   uv sync
   ```

3. **Verify installation**:
   ```bash
   uv run python --version
   ```

The project requires Python >= 3.11 and automatically installs all dependencies including TensorFlow, PyTorch, timm, and other required packages.

## Configuration

The Makefile uses environment variables for paths to test images and fine-tuning datasets. You can configure these in two ways:

1. **Using a `.env` file (recommended):**
   ```bash
   cp .env.sample .env
   ```
   Then edit `.env` and update the paths to match your system:
   - `TEST_IMAGE_DIR`: Directory containing test images for inference and evaluation
   - `FINE_TUNE_TRAIN_CSV`: Path to training CSV file
   - `FINE_TUNE_VAL_CSV`: Path to validation CSV file
   - `FINE_TUNE_IMAGE_ROOT`: Root directory for fine-tuning images
   - `FINE_TUNE_OUTPUT_PATH`: Output path for fine-tuned model

2. **Using environment variables:**
   Export the variables in your shell before running make commands:
   ```bash
   export TEST_IMAGE_DIR=/path/to/test/images
   export FINE_TUNE_TRAIN_CSV=/path/to/train.csv
   # ... etc
   ```

The Makefile will automatically load variables from `.env` if it exists, or use environment variables if set.

## Running Commands

All commands are available through the Makefile. Configure paths using the `.env` file or environment variables as described in the Configuration section above.

### Downloading SpeciesNet Model

Download the official SpeciesNet Keras model from Kaggle:

```bash
make download_speciesnet
```

This downloads and extracts the model files (`.keras` and `.labels.txt`) to the current directory.

### Converting Keras to PyTorch

Convert a Keras SpeciesNet model to PyTorch format:

```bash
make convert
```

This will:
- Load the Keras model (`always_crop_99710272_22x8_v12_epoch_00148.keras`)
- Convert weights to PyTorch/timm format
- Save as a PyTorch checkpoint (`.pt` file)
- Optionally test on sample images to verify conversion accuracy

You can customize the conversion by editing the `convert` target in the Makefile or running directly:

```bash
uv run python -m speciesnet_convert.convert \
    --labels_path <labels_file> \
    --variant m \
    --save_path <output.pt> \
    <model.keras>
```

### Running Inference

**PyTorch Inference:**
```bash
make inference
```

**Keras Inference (for comparison):**
```bash
make inference_keras
```

Both commands run inference on images in the test directory and print predictions with confidence scores.

### Evaluating Conversion Accuracy

Compare predictions between the original Keras model and the converted PyTorch model:

```bash
make evaluate
```

This will:
- Run inference on both models
- Compare predictions
- Report agreement rate, confidence differences, and top-k agreement metrics
- Show disagreements between the two models

You can also limit evaluation to a subset of images:

```bash
uv run python -m speciesnet_convert.evaluate \
    <keras_model.keras> \
    <labels.labels.txt> \
    <torch_checkpoint.pt> \
    <image_dir> \
    --max_images 100
```

### Fine-Tuning on Custom Data

Fine-tune a pretrained model on your own dataset:

```bash
make tune
```

The fine-tuning script expects CSV files with image paths and labels. Customize the paths in the Makefile `tune` target or run directly:

```bash
uv run python -m speciesnet_convert.tune \
    <checkpoint.pt> \
    <train.csv> \
    <val.csv> \
    --image_root <path_to_images> \
    --label_column "label" \
    --file_path_column "file_path" \
    --output fine_tuned_model.pt \
    --epochs 10 \
    --batch_size 32 \
    --learning_rate 0.001
```

**CSV Format:**
The CSV files should contain at least two columns:
- Label column (default: `"label"`): Contains the class names
- File path column (default: `"file_path"`): Contains relative or absolute paths to images

If using relative paths, specify `--image_root` to set the base directory.

### Code Quality

**Check for linting errors:**
```bash
make lint
```

**Format code and fix auto-fixable issues:**
```bash
make format
```

Both commands use `ruff` and run within the uv environment.

## Project Structure

```
speciesnet_convert/
├── convert.py          # Keras to PyTorch conversion
├── inference_keras.py  # Keras inference
├── inference_torch.py  # PyTorch inference
├── evaluate.py         # Compare Keras vs PyTorch predictions
└── tune.py            # Fine-tuning on custom datasets
```
