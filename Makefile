.PHONY: download_speciesnet convert inference inference_keras evaluate tune lint format

# images for testing and comparing outputs after conversion
TEST_IMAGE_DIR=~/code/zamba-wildlabs/test_cache

# data for fine-tuning
FINE_TUNE_TRAIN_CSV=~/code/zamba-web/backend/test_assets/ena24_bear_crow.csv
FINE_TUNE_VAL_CSV=~/code/zamba-web/backend/test_assets/ena24_bear_crow.csv
FINE_TUNE_IMAGE_ROOT=~/code/zamba-web/backend/test_assets/ena24_bear_crow
FINE_TUNE_OUTPUT_PATH=bear-crow-model.pth


download_speciesnet:
	curl -L -o model.tar.gz \
	https://www.kaggle.com/api/v1/models/google/speciesnet/keras/v4.0.0a/3/download && \
	tar -xzf model.tar.gz && \
	rm model.tar.gz

convert:
	uv run python -m speciesnet_convert.convert \
                --labels_path always_crop_99710272_22x8_v12_epoch_00148.labels.txt \
                --variant m \
                --save_path always_crop_99710272_22x8_v12_epoch_00148.pth \
                --test_images $(TEST_IMAGE_DIR) \
                --debug \
                always_crop_99710272_22x8_v12_epoch_00148.keras

inference:
	uv run python speciesnet_convert/inference.py \
		always_crop_99710272_22x8_v12_epoch_00148.pth \
		$(TEST_IMAGE_DIR)

inference_keras:
	uv run python speciesnet_convert/inference_keras.py \
		always_crop_99710272_22x8_v12_epoch_00148.keras \
		always_crop_99710272_22x8_v12_epoch_00148.labels.txt \
		$(TEST_IMAGE_DIR)

evaluate:
	uv run python speciesnet_convert/evaluate.py \
		always_crop_99710272_22x8_v12_epoch_00148.keras \
		always_crop_99710272_22x8_v12_epoch_00148.labels.txt \
		always_crop_99710272_22x8_v12_epoch_00148.pth \
		$(TEST_IMAGE_DIR)

tune:
	uv run python -m speciesnet_convert.tune \
		always_crop_99710272_22x8_v12_epoch_00148.pth \
		$(FINE_TUNE_TRAIN_CSV) \
		$(FINE_TUNE_VAL_CSV) \
		--image_root $(FINE_TUNE_IMAGE_ROOT) \
		--label_column "label" \
		--file_path_column "filepath" \
		--output $(FINE_TUNE_OUTPUT_PATH) \
		--epochs 5 \
		--batch_size 6

infer_tuned:
	uv run python speciesnet_convert/inference_torch.py \
		$(FINE_TUNE_OUTPUT_PATH) \
		$(FINE_TUNE_IMAGE_ROOT)

## Environment
env:
	uv sync


# LINTING AND FORMATTING

lint:
	uv run ruff check speciesnet_convert/

format:
	uv run ruff format speciesnet_convert/
	uv run ruff check --fix speciesnet_convert/