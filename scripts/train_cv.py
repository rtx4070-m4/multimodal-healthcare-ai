#!/usr/bin/env python3
"""
Computer Vision Training Script — Train medical image diagnosis models
Usage: python scripts/train_cv.py --model resnet50 --task tumor_detection --epochs 50
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
import mlflow
from PIL import Image
from loguru import logger
from tqdm import tqdm

from src.computer_vision.medical_image_model import (
    MedicalImageClassifier,
    MedicalImagePreprocessor,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train CV medical image model")
    parser.add_argument("--model", default="resnet50", choices=["resnet50", "efficientnet_b4", "vit"])
    parser.add_argument("--task", default="tumor_detection")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_classes", type=int, default=3)
    parser.add_argument("--output_dir", default="models/cv")
    parser.add_argument("--data_dir", default="data/processed/medical_images")
    parser.add_argument("--mlflow_uri", default="http://localhost:5000")
    return parser.parse_args()


class SyntheticMedicalDataset(Dataset):
    """Synthetic dataset for demonstration purposes."""

    def __init__(self, num_samples: int = 500, num_classes: int = 3, image_size: int = 224):
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.image_size = image_size

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # Generate synthetic data
        np.random.seed(42)
        self.data = []
        for i in range(num_samples):
            label = i % num_classes
            # Different intensity patterns per class
            base_intensity = 0.3 + label * 0.2
            image = np.random.normal(base_intensity, 0.1, (image_size, image_size, 3))
            image = np.clip(image, 0, 1)
            image = (image * 255).astype(np.uint8)
            self.data.append((image, label))

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        image_array, label = self.data[idx]
        image = Image.fromarray(image_array)
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)


class MedicalImageDataset(Dataset):
    """Load medical images from directory structure."""

    def __init__(self, data_dir: str, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.samples = []
        self.classes = []

        if self.data_dir.exists():
            for class_dir in sorted(self.data_dir.iterdir()):
                if class_dir.is_dir():
                    self.classes.append(class_dir.name)
                    class_idx = len(self.classes) - 1
                    for img_path in class_dir.glob("*.jpg"):
                        self.samples.append((str(img_path), class_idx))
                    for img_path in class_dir.glob("*.png"):
                        self.samples.append((str(img_path), class_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Training", leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return total_loss / len(loader), correct / total


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Validation", leave=False):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    metrics = {"val_loss": total_loss / len(loader), "val_acc": correct / total}

    # ROC-AUC
    try:
        from sklearn.metrics import roc_auc_score
        all_probs = np.array(all_probs)
        all_labels = np.array(all_labels)
        if len(np.unique(all_labels)) > 1:
            auc = roc_auc_score(all_labels, all_probs, multi_class="ovr", average="weighted")
            metrics["val_roc_auc"] = round(auc, 4)
    except Exception:
        pass

    return metrics


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Training {args.model} on {device}")

    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment(f"cv_{args.task}_{args.model}")

    # Load dataset
    data_path = Path(args.data_dir)
    if data_path.exists() and any(data_path.iterdir()):
        logger.info(f"Loading dataset from {data_path}")
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        full_dataset = MedicalImageDataset(str(data_path), transform=transform)
        args.num_classes = len(full_dataset.classes)
    else:
        logger.warning("No dataset found. Using synthetic data for demonstration.")
        full_dataset = SyntheticMedicalDataset(
            num_samples=1000, num_classes=args.num_classes
        )

    # Split dataset
    val_size = int(0.2 * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, num_workers=2)

    logger.info(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Classes: {args.num_classes}")

    # Initialize model
    model = MedicalImageClassifier(
        backbone=args.model,
        num_classes=args.num_classes,
        pretrained=True,
        task=args.task,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    # Training loop
    output_dir = Path(args.output_dir) / f"{args.model}_{args.task}"
    output_dir.mkdir(parents=True, exist_ok=True)

    best_val_acc = 0
    best_model_path = output_dir / "best_model.pt"

    with mlflow.start_run():
        mlflow.log_params(vars(args))

        for epoch in range(args.epochs):
            train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
            val_metrics = validate(model, val_loader, criterion, device)
            scheduler.step()

            mlflow.log_metrics({
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                **val_metrics,
            }, step=epoch)

            logger.info(
                f"Epoch {epoch+1}/{args.epochs} | "
                f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
                f"Val Acc: {val_metrics['val_acc']:.4f}"
            )

            # Save best model
            if val_metrics["val_acc"] > best_val_acc:
                best_val_acc = val_metrics["val_acc"]
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": best_val_acc,
                    "args": vars(args),
                }, best_model_path)
                logger.info(f"  -> New best model saved (val_acc={best_val_acc:.4f})")

        mlflow.log_metric("best_val_acc", best_val_acc)
        logger.info(f"\nTraining complete. Best val acc: {best_val_acc:.4f}")
        logger.info(f"Model saved to: {best_model_path}")


if __name__ == "__main__":
    main()
