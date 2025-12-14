.PHONY: download_speciesnet convert inference inference_keras evaluate tune lint format

# load .env to get image directories
include .env


download_speciesnet:
	curl -L -o model.tar.gz \
	https://www.kaggle.com/api/v1/models/google/speciesnet/keras/v4.0.0a/3/download && \
	tar -xzf model.tar.gz && \
	rm model.tar.gz

convert:
	uv run python -m speciesnet_convert.convert \
                --labels_path always_crop_99710272_22x8_v12_epoch_00148.labels.txt \
                --variant m \
                --debug \
                $(if $(TEST_IMAGE_DIR),--test_images $(TEST_IMAGE_DIR)) \
                $(if $(USE_MEGADETECTOR),--use_megadetector) \
                $(if $(MEGADETECTOR_THRESHOLD),--megadetector_threshold $(MEGADETECTOR_THRESHOLD)) \
                $(if $(MEGADETECTOR_MODEL),--megadetector_model $(MEGADETECTOR_MODEL)) \
                $(if $(OUTPUT_CSV),--output_csv $(OUTPUT_CSV)) \
                always_crop_99710272_22x8_v12_epoch_00148.keras

inference_torch:
	uv run python speciesnet_convert/inference_torch.py \
		always_crop_99710272_22x8_v12_epoch_00148__convert_v0.0.2.pt \
		$(TEST_IMAGE_DIR) \
		$(if $(USE_MEGADETECTOR),--use_megadetector) \
		$(if $(MEGADETECTOR_THRESHOLD),--megadetector_threshold $(MEGADETECTOR_THRESHOLD)) \
		$(if $(MEGADETECTOR_MODEL),--megadetector_model $(MEGADETECTOR_MODEL)) \
		$(if $(OUTPUT_CSV),--output_csv $(OUTPUT_CSV))

inference_keras:
	uv run python speciesnet_convert/inference_keras.py \
		always_crop_99710272_22x8_v12_epoch_00148.keras \
		always_crop_99710272_22x8_v12_epoch_00148.labels.txt \
		$(TEST_IMAGE_DIR) \
		$(if $(USE_MEGADETECTOR),--use_megadetector) \
		$(if $(MEGADETECTOR_THRESHOLD),--megadetector_threshold $(MEGADETECTOR_THRESHOLD)) \
		$(if $(MEGADETECTOR_MODEL),--megadetector_model $(MEGADETECTOR_MODEL)) \
		$(if $(OUTPUT_CSV),--output_csv $(OUTPUT_CSV))

evaluate:
	uv run python speciesnet_convert/evaluate.py \
		always_crop_99710272_22x8_v12_epoch_00148.keras \
		always_crop_99710272_22x8_v12_epoch_00148.labels.txt \
		always_crop_99710272_22x8_v12_epoch_00148__convert_v0.0.2.pt \
		$(TEST_IMAGE_DIR) \
		$(if $(USE_MEGADETECTOR),--use_megadetector) \
		$(if $(MEGADETECTOR_THRESHOLD),--megadetector_threshold $(MEGADETECTOR_THRESHOLD)) \
		$(if $(MEGADETECTOR_MODEL),--megadetector_model $(MEGADETECTOR_MODEL)) \
		$(if $(OUTPUT_CSV),--output_csv $(OUTPUT_CSV))

tune:
	uv run python -m speciesnet_convert.tune \
		always_crop_99710272_22x8_v12_epoch_00148__convert_v0.0.2.pt \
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
		$(FINE_TUNE_IMAGE_ROOT) \
		$(if $(USE_MEGADETECTOR),--use_megadetector) \
		$(if $(MEGADETECTOR_THRESHOLD),--megadetector_threshold $(MEGADETECTOR_THRESHOLD)) \
		$(if $(MEGADETECTOR_MODEL),--megadetector_model $(MEGADETECTOR_MODEL)) \
		$(if $(OUTPUT_CSV),--output_csv $(OUTPUT_CSV))

## Environment
env:
	uv sync


# LINTING AND FORMATTING

lint:
	uv run ruff check speciesnet_convert/

format:
	uv run ruff format speciesnet_convert/
	uv run ruff check --fix speciesnet_convert/