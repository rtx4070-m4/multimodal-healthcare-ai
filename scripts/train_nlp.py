#!/usr/bin/env python3
"""
NLP Training Script — Train mental health detection models
Usage: python scripts/train_nlp.py --model bert --task depression --epochs 10
"""

import argparse
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch
import mlflow
from loguru import logger

from src.nlp.mental_health_model import (
    MentalHealthClassifier,
    NLPPreprocessor,
    NLPTrainer,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train NLP mental health model")
    parser.add_argument("--model", default="bert", choices=["bert", "biobert", "roberta", "longformer"])
    parser.add_argument("--task", default="depression", choices=["depression", "suicide_risk", "anxiety", "ptsd"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--output_dir", default="models/nlp")
    parser.add_argument("--data_path", default="data/processed/mental_health_dataset.csv")
    parser.add_argument("--mlflow_uri", default="http://localhost:5000")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_or_generate_data(data_path: str, task: str):
    """Load dataset or generate synthetic data if not available."""
    if Path(data_path).exists():
        logger.info(f"Loading dataset from {data_path}")
        df = pd.read_csv(data_path)
        texts = df["text"].tolist()
        labels = df["label"].tolist()
        return texts, labels

    logger.warning(f"No dataset at {data_path}. Generating synthetic data for demonstration.")

    # Generate synthetic mental health text data
    task_templates = {
        "depression": {
            0: [
                "I feel great today and looking forward to tomorrow.",
                "Had a productive day at work and spent time with friends.",
                "Feeling energetic and motivated to accomplish my goals.",
            ],
            1: [
                "Everything feels a bit heavy lately but I'm managing.",
                "Some days are harder than others, but I try to stay positive.",
                "Feeling a bit down but I think it will pass.",
            ],
            2: [
                "I can't find motivation to do anything anymore.",
                "Most days I just want to stay in bed and do nothing.",
                "I feel empty inside and nothing brings me joy.",
            ],
            3: [
                "I feel completely hopeless. Nothing will ever get better.",
                "I can barely function. The darkness is overwhelming.",
                "I see no point in anything. I'm completely numb.",
            ],
        },
        "suicide_risk": {
            0: ["I'm having a tough time but I'll get through it.",
                "Life has challenges but I have support from my family."],
            1: ["Sometimes I think about not being here anymore but it's just a passing thought.",
                "I've had some dark thoughts but I don't act on them."],
            2: ["I think about ending my life more often now.",
                "I've been making plans to hurt myself."],
            3: ["I have a plan and I intend to go through with it.",
                "I've said goodbye to everyone. I can't go on."],
        },
        "anxiety": {
            0: ["I feel calm and at ease today.",
                "I'm comfortable in social situations."],
            1: ["I feel a bit nervous about upcoming events.",
                "Some worry but nothing I can't handle."],
            2: ["I feel anxious most of the time and it's affecting my work.",
                "Constant worry and racing thoughts are hard to control."],
            3: ["Severe panic attacks daily. I can't leave my house.",
                "Completely paralyzed by fear and anxiety."],
        },
        "ptsd": {
            0: ["No history of trauma. Feeling safe and secure.",
                "Life has been stable and uneventful."],
            1: ["I experienced something traumatic but I'm processing it well.",
                "Occasional flashbacks but mostly under control with therapy."],
        },
    }

    templates = task_templates.get(task, task_templates["depression"])
    texts, labels = [], []

    for label, examples in templates.items():
        # Augment each example 20x for realistic dataset size
        for _ in range(20):
            for text in examples:
                texts.append(text)
                labels.append(label)

    # Shuffle
    indices = np.random.permutation(len(texts))
    texts = [texts[i] for i in indices]
    labels = [labels[i] for i in indices]

    logger.info(f"Generated {len(texts)} synthetic samples for {task}")
    return texts, labels


def main():
    args = parse_args()

    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Setup MLflow
    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment(f"nlp_{args.task}_{args.model}")

    logger.info(f"Training {args.model} for {args.task} detection")
    logger.info(f"Epochs: {args.epochs}, Batch size: {args.batch_size}, LR: {args.lr}")

    # Load data
    texts, labels = load_or_generate_data(args.data_path, args.task)
    logger.info(f"Dataset: {len(texts)} samples, {len(set(labels))} classes")

    # Convert labels to int if string
    if labels and isinstance(labels[0], str):
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        labels = le.fit_transform(labels).tolist()
        logger.info(f"Label mapping: {dict(enumerate(le.classes_))}")

    # Initialize model and preprocessor
    num_labels = len(set(labels))
    model = MentalHealthClassifier(
        model_name=args.model,
        task=args.task,
        num_labels=num_labels,
    )
    preprocessor = NLPPreprocessor(
        model_name=args.model,
        max_length=args.max_length,
    )

    # Initialize trainer
    config = {
        "model_name": args.model,
        "task": args.task,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "max_length": args.max_length,
        "num_labels": num_labels,
    }

    trainer = NLPTrainer(
        model=model,
        preprocessor=preprocessor,
        config=config,
        mlflow_experiment=f"nlp_{args.task}_{args.model}",
    )

    # Prepare datasets
    logger.info("Preparing datasets...")
    train_dataset, val_dataset = trainer.prepare_dataset(texts, labels)

    # Create output directory
    output_dir = Path(args.output_dir) / f"{args.model}_{args.task}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Train
    logger.info("Starting training...")
    metrics = trainer.train(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        output_dir=str(output_dir),
    )

    logger.info(f"\n{'='*50}")
    logger.info("TRAINING COMPLETE")
    logger.info(f"{'='*50}")
    for k, v in metrics.items():
        logger.info(f"  {k}: {v:.4f}")

    logger.info(f"\nModel saved to: {output_dir}")


if __name__ == "__main__":
    main()
