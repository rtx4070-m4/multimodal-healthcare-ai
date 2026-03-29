#!/usr/bin/env python3
"""
Multimodal Fusion Training Script
Usage: python scripts/train_multimodal.py --epochs 20 --batch_size 16
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import numpy as np
import mlflow
from torch.utils.data import Dataset, DataLoader
from loguru import logger

from src.multimodal.fusion_model import MultimodalFusionTransformer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output_dir", default="models/multimodal")
    parser.add_argument("--mlflow_uri", default="http://localhost:5000")
    return parser.parse_args()


class SyntheticMultimodalDataset(Dataset):
    """Synthetic multimodal dataset for testing fusion training."""

    def __init__(self, n_samples: int = 500, nlp_dim: int = 768, cv_dim: int = 2048, clinical_dim: int = 64):
        np.random.seed(42)
        self.n = n_samples

        # Simulate embeddings from each modality
        self.nlp_embs = torch.randn(n_samples, nlp_dim) * 0.1
        self.cv_embs = torch.randn(n_samples, cv_dim) * 0.1
        self.clinical_embs = torch.randn(n_samples, clinical_dim) * 0.1

        # Labels: 0=low, 1=medium, 2=high, 3=critical
        self.labels = torch.randint(0, 4, (n_samples,))

        # Risk scores (continuous)
        self.risk_scores = torch.FloatTensor([l.item() / 3.0 for l in self.labels])

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return {
            "nlp": self.nlp_embs[idx],
            "cv": self.cv_embs[idx],
            "clinical": self.clinical_embs[idx],
            "risk_class": self.labels[idx],
            "risk_score": self.risk_scores[idx],
        }


def train_fusion_model(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Training multimodal fusion on {device}")

    # Dataset
    dataset = SyntheticMultimodalDataset(n_samples=800)
    val_dataset = SyntheticMultimodalDataset(n_samples=200)

    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)

    # Model
    model = MultimodalFusionTransformer(
        nlp_dim=768, cv_dim=2048, clinical_dim=64,
        fusion_dim=256, num_heads=8, num_fusion_layers=3,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs,
        steps_per_epoch=len(train_loader),
    )

    classification_criterion = nn.CrossEntropyLoss()
    regression_criterion = nn.MSELoss()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment("multimodal_fusion")

    with mlflow.start_run():
        mlflow.log_params(vars(args))

        for epoch in range(args.epochs):
            # Training
            model.train()
            train_loss = 0

            for batch in train_loader:
                nlp = batch["nlp"].to(device)
                cv = batch["cv"].to(device)
                clinical = batch["clinical"].to(device)
                risk_classes = batch["risk_class"].to(device)
                risk_scores = batch["risk_score"].to(device)

                optimizer.zero_grad()
                outputs = model(nlp_embedding=nlp, cv_embedding=cv, clinical_embedding=clinical)

                cls_loss = classification_criterion(outputs["risk_class_logits"], risk_classes)
                reg_loss = regression_criterion(outputs["risk_score"].squeeze(), risk_scores)
                loss = cls_loss + 0.5 * reg_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                train_loss += loss.item()

            # Validation
            model.eval()
            val_loss = 0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for batch in val_loader:
                    nlp = batch["nlp"].to(device)
                    cv = batch["cv"].to(device)
                    clinical = batch["clinical"].to(device)
                    risk_classes = batch["risk_class"].to(device)
                    risk_scores = batch["risk_score"].to(device)

                    outputs = model(nlp_embedding=nlp, cv_embedding=cv, clinical_embedding=clinical)

                    cls_loss = classification_criterion(outputs["risk_class_logits"], risk_classes)
                    reg_loss = regression_criterion(outputs["risk_score"].squeeze(), risk_scores)
                    loss = cls_loss + 0.5 * reg_loss

                    val_loss += loss.item()
                    preds = outputs["risk_class_logits"].argmax(dim=1)
                    val_correct += (preds == risk_classes).sum().item()
                    val_total += risk_classes.size(0)

            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            val_acc = val_correct / val_total

            mlflow.log_metrics({
                "train_loss": round(avg_train_loss, 4),
                "val_loss": round(avg_val_loss, 4),
                "val_acc": round(val_acc, 4),
            }, step=epoch)

            logger.info(
                f"Epoch {epoch+1}/{args.epochs} | "
                f"Train: {avg_train_loss:.4f} | "
                f"Val: {avg_val_loss:.4f} | "
                f"Val Acc: {val_acc:.4f}"
            )

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": best_val_loss,
                    "args": vars(args),
                }, output_dir / "fusion_model.pt")
                logger.info(f"  -> Best model saved")

        logger.info(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
        logger.info(f"Model saved to: {output_dir / 'fusion_model.pt'}")


def main():
    args = parse_args()
    train_fusion_model(args)


if __name__ == "__main__":
    main()
