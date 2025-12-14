import argparse
import logging
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import timm
from PIL import Image
import torchvision.transforms as transforms

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


class ImageDataset(Dataset):
    """Dataset for image classification with labels loaded from CSV."""

    def __init__(
        self,
        csv_path: Path,
        label_column: str,
        file_path_column: str,
        transform=None,
        label_order=None,
        image_root=None,
    ):
        """
        Args:
            csv_path: Path to CSV file containing image paths and labels
            label_column: Name of the column containing labels
            file_path_column: Name of the column containing image file paths
            transform: Optional transform to apply to images
            label_order: Optional list of labels in desired order (for consistent indexing across datasets)
            image_root: Optional root directory that CSV file paths are relative to
        """
        self.transform = transform

        # Load CSV
        logging.info(f"Loading dataset from CSV: {csv_path}")
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            raise ValueError(f"Failed to load CSV file: {e}")

        # Validate columns exist
        if label_column not in df.columns:
            raise ValueError(
                f"Label column '{label_column}' not found in CSV. Available columns: {list(df.columns)}"
            )
        if file_path_column not in df.columns:
            raise ValueError(
                f"File path column '{file_path_column}' not found in CSV. Available columns: {list(df.columns)}"
            )

        # Get unique labels and create mapping
        unique_labels = sorted(df[label_column].unique().tolist())

        # Use provided label_order if available, otherwise use unique labels from this dataset
        if label_order is not None:
            # Ensure all labels in this dataset are in label_order
            missing_labels = set(unique_labels) - set(label_order)
            if missing_labels:
                raise ValueError(
                    f"Dataset contains labels not in provided label_order: {missing_labels}"
                )
            self.label_names = label_order
        else:
            self.label_names = unique_labels

        self.num_classes = len(self.label_names)
        self.label_to_idx = {label: idx for idx, label in enumerate(self.label_names)}

        # Load samples
        self.samples = []
        image_root_path = Path(image_root) if image_root else None

        for _, row in df.iterrows():
            img_path_str = row[file_path_column]
            label = row[label_column]

            # Join with image_root if provided, otherwise use path as-is
            if image_root_path:
                img_path = image_root_path / img_path_str
            else:
                img_path = Path(img_path_str)

            if not img_path.exists():
                logging.warning(f"Image file not found: {img_path}")
                continue

            label_idx = self.label_to_idx[label]
            self.samples.append((img_path, label_idx))

        logging.info(
            f"Loaded {len(self.samples)} images from {self.num_classes} classes"
        )
        logging.info(f"Classes: {self.label_names}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            logging.error(f"Failed to load image {img_path}: {e}")
            # Return a black image as fallback
            img = Image.new("RGB", (480, 480), (0, 0, 0))

        if self.transform:
            img = self.transform(img)

        return img, label


def load_pretrained_model(checkpoint_path: Path, num_classes: int, variant: str = "m"):
    """
    Load a pretrained EfficientNetV2 model from checkpoint.

    Args:
        checkpoint_path: Path to the checkpoint file (.pt)
        num_classes: Number of classes for the new classifier head
        variant: Model variant (b0, b1, b2, b3, s, m, l)

    Returns:
        Model with pretrained weights (except classifier head if num_classes changed)
    """
    logging.info(f"Loading checkpoint from: {checkpoint_path}")

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as e:
        logging.error(f"Failed to load checkpoint file: {e}", exc_info=True)
        return None

    if "state_dict" not in checkpoint:
        logging.error("Checkpoint file is missing 'state_dict'.")
        return None

    # Get original num_classes from checkpoint if available
    original_num_classes = None
    if "hyper_parameters" in checkpoint:
        hparams = checkpoint["hyper_parameters"]
        if "num_classes" in hparams:
            original_num_classes = hparams.get("num_classes")
        elif "species" in hparams:
            original_num_classes = len(hparams["species"])

        logging.info(f"Original model had {original_num_classes} classes")

    # Create model
    model_name = f"tf_efficientnetv2_{variant}" if "model_name" not in hparams else hparams["model_name"]
    logging.info(f"Creating model: {model_name} with {num_classes} classes")

    model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)

    # Load state dict
    state_dict = checkpoint["state_dict"]

    # remove "model." prefix from state dict keys, which is added by pytorch lightning if present
    state_dict = {k.replace("model.", ""): v for k, v in state_dict.items()}

    # If num_classes changed, we need to handle the classifier head differently
    if original_num_classes and original_num_classes != num_classes:
        logging.info(
            f"Adapting classifier head from {original_num_classes} to {num_classes} classes"
        )
        # Remove classifier weights from state dict
        classifier_keys = [
            k for k in state_dict.keys() if "classifier" in k or "head" in k
        ]
        for k in classifier_keys:
            del state_dict[k]
            logging.debug(f"Removed classifier key: {k}")

        # Load partial state dict (excluding classifier)
        model.load_state_dict(state_dict, strict=False)
    else:
        # Load full state dict
        try:
            model.load_state_dict(state_dict, strict=True)
        except Exception as e:
            logging.warning(
                f"Failed to load state_dict strictly: {e}. Trying with strict=False..."
            )
            model.load_state_dict(state_dict, strict=False)

    logging.info("Model loaded successfully")
    return model


def get_transforms(train: bool = True):
    """Get data transforms for training or validation."""
    if train:
        return transforms.Compose(
            [
                transforms.Resize(
                    (480, 480),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.5000, 0.5000, 0.5000], std=[0.5000, 0.5000, 0.5000]
                ),
            ]
        )
    else:
        return transforms.Compose(
            [
                transforms.Resize(
                    (480, 480),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.5000, 0.5000, 0.5000], std=[0.5000, 0.5000, 0.5000]
                ),
            ]
        )


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(dataloader):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        if (batch_idx + 1) % 10 == 0:
            logging.info(
                f"  Batch {batch_idx + 1}/{len(dataloader)}, Loss: {loss.item():.4f}"
            )

    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device):
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune a PyTorch EfficientNetV2 model on new labels."
    )
    parser.add_argument(
        "checkpoint",
        type=str,
        help="Path to the pretrained checkpoint file (.pt).",
    )
    parser.add_argument(
        "train_csv",
        type=str,
        help="Path to CSV file with training data.",
    )
    parser.add_argument(
        "val_csv",
        type=str,
        help="Path to CSV file with validation data.",
    )
    parser.add_argument(
        "--label_column",
        type=str,
        default="label",
        help="Name of the column containing labels (default: 'label').",
    )
    parser.add_argument(
        "--file_path_column",
        type=str,
        default="file_path",
        help="Name of the column containing image file paths (default: 'file_path').",
    )
    parser.add_argument(
        "--image_root",
        type=str,
        default=None,
        help="Root directory that CSV file paths are relative to. If not provided, paths are treated as absolute or relative to current directory.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="fine_tuned_model.pt",
        help="Output path for the fine-tuned checkpoint.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="m",
        choices=["b0", "b1", "b2", "b3", "s", "m", "l"],
        help="Model variant (default: m).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs (default: 10).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size (default: 32).",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=0.001,
        help="Learning rate (default: 0.001).",
    )
    parser.add_argument(
        "--freeze_backbone",
        action="store_true",
        help="Freeze the backbone and only train the classifier head.",
    )
    args = parser.parse_args()

    # Validate paths
    checkpoint_path = Path(args.checkpoint)
    train_csv_path = Path(args.train_csv)
    val_csv_path = Path(args.val_csv)
    output_path = Path(args.output)

    if not checkpoint_path.is_file():
        logging.error(f"Checkpoint file not found: {checkpoint_path}")
        return

    if not train_csv_path.is_file():
        logging.error(f"Training CSV file not found: {train_csv_path}")
        return

    if not val_csv_path.is_file():
        logging.error(f"Validation CSV file not found: {val_csv_path}")
        return

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # Validate image_root if provided
    image_root_path = Path(args.image_root) if args.image_root else None
    if image_root_path and not image_root_path.is_dir():
        logging.error(f"Image root directory not found: {image_root_path}")
        return

    # Create datasets first to get number of classes
    logging.info("Loading training dataset...")
    train_dataset = ImageDataset(
        train_csv_path,
        args.label_column,
        args.file_path_column,
        transform=get_transforms(train=True),
        image_root=image_root_path,
    )

    # Check validation CSV labels before creating dataset
    val_df = pd.read_csv(val_csv_path)
    val_unique_labels = sorted(val_df[args.label_column].unique().tolist())
    train_unique_labels = train_dataset.label_names

    # Verify both datasets have compatible labels
    if set(train_unique_labels) != set(val_unique_labels):
        logging.warning("Training and validation datasets have different labels!")
        logging.warning(f"Train labels: {train_unique_labels}")
        logging.warning(f"Val labels: {val_unique_labels}")
        # Use union of all labels
        all_labels = sorted(set(train_unique_labels) | set(val_unique_labels))
        num_classes = len(all_labels)
        logging.info(f"Using {num_classes} classes (union of train and val labels)")
        # Recreate datasets with unified label order
        train_dataset = ImageDataset(
            train_csv_path,
            args.label_column,
            args.file_path_column,
            transform=get_transforms(train=True),
            label_order=all_labels,
            image_root=image_root_path,
        )
    else:
        num_classes = train_dataset.num_classes

    logging.info("Loading validation dataset...")
    # Use train dataset's label order to ensure consistent indexing
    val_dataset = ImageDataset(
        val_csv_path,
        args.label_column,
        args.file_path_column,
        transform=get_transforms(train=False),
        label_order=train_dataset.label_names,
        image_root=image_root_path,
    )

    logging.info(f"Fine-tuning for {num_classes} classes")

    # Load pretrained model
    model = load_pretrained_model(checkpoint_path, num_classes, args.variant)
    if model is None:
        logging.error("Failed to load model")
        return

    model = model.to(device)

    # Freeze backbone if requested
    if args.freeze_backbone:
        logging.info("Freezing backbone layers")
        for name, param in model.named_parameters():
            if "classifier" not in name and "head" not in name:
                param.requires_grad = False

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True if torch.cuda.is_available() else False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True if torch.cuda.is_available() else False,
    )

    # Setup loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.learning_rate,
        weight_decay=0.01,
    )

    # Training loop
    logging.info(f"Starting training for {args.epochs} epochs...")
    best_val_acc = 0.0

    for epoch in range(args.epochs):
        logging.info(f"\nEpoch {epoch + 1}/{args.epochs}")
        logging.info("-" * 50)

        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        logging.info(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")

        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        logging.info(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            logging.info(f"New best validation accuracy: {best_val_acc:.2f}%")

            # Save checkpoint
            checkpoint_data = {
                "state_dict": model.state_dict(),
                "hyper_parameters": {
                    "timm_name": f"tf_efficientnetv2_{args.variant}",
                    "variant": args.variant,
                    "num_classes": num_classes,
                    "labels": train_dataset.label_names,
                },
                "epoch": epoch + 1,
                "val_acc": val_acc,
                "train_acc": train_acc,
            }
            torch.save(checkpoint_data, output_path)
            logging.info(f"Saved checkpoint to: {output_path}")

    logging.info(f"\nTraining complete! Best validation accuracy: {best_val_acc:.2f}%")
    logging.info(f"Final model saved to: {output_path}")


if __name__ == "__main__":
    main()
