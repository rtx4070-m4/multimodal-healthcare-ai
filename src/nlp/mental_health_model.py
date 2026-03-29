"""
NLP Mental Health Detection Module
Supports: BERT, BioBERT, RoBERTa, Longformer
Tasks: Depression, Suicide Risk, Anxiety, PTSD
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, EarlyStoppingCallback
)
from datasets import Dataset
import mlflow
from loguru import logger


class MentalHealthClassifier(nn.Module):
    """
    Transformer-based mental health text classifier.
    Supports multi-task classification with shared encoder.
    """

    SUPPORTED_MODELS = {
        "bert": "bert-base-uncased",
        "biobert": "dmis-lab/biobert-v1.1",
        "roberta": "roberta-base",
        "longformer": "allenai/longformer-base-4096",
        "mental_bert": "mental/mental-bert-base-uncased",
    }

    TASK_LABELS = {
        "depression": ["no_depression", "mild", "moderate", "severe"],
        "suicide_risk": ["no_risk", "low", "medium", "high"],
        "anxiety": ["no_anxiety", "mild", "moderate", "severe"],
        "ptsd": ["no_ptsd", "ptsd"],
    }

    def __init__(
        self,
        model_name: str = "bert",
        task: str = "depression",
        num_labels: Optional[int] = None,
        dropout: float = 0.3,
        freeze_encoder: bool = False,
    ):
        super().__init__()
        self.task = task
        self.model_name = model_name
        self.labels = self.TASK_LABELS.get(task, ["negative", "positive"])
        self.num_labels = num_labels or len(self.labels)

        # Load pretrained model
        hf_model_name = self.SUPPORTED_MODELS.get(model_name, model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            hf_model_name,
            num_labels=self.num_labels,
            ignore_mismatched_sizes=True,
        )

        # Optional encoder freezing for transfer learning
        if freeze_encoder:
            for param in self.model.base_model.parameters():
                param.requires_grad = False

        # Additional classification head with dropout
        hidden_size = self.model.config.hidden_size
        self.classifier_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, self.num_labels),
        )

        logger.info(f"Initialized {model_name} for {task} with {self.num_labels} labels")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            labels=labels,
        )
        return outputs

    def get_embeddings(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Extract CLS token embeddings for downstream use."""
        with torch.no_grad():
            outputs = self.model.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
        return outputs.last_hidden_state[:, 0, :]  # CLS token


class NLPPreprocessor:
    """Text preprocessing pipeline for mental health text."""

    def __init__(self, model_name: str = "bert", max_length: int = 512):
        hf_model_name = MentalHealthClassifier.SUPPORTED_MODELS.get(model_name, model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(hf_model_name)
        self.max_length = max_length

    def preprocess(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        """Tokenize and encode texts."""
        import re

        cleaned = []
        for text in texts:
            # Basic cleaning
            text = re.sub(r'http\S+|www\S+', '[URL]', text)
            text = re.sub(r'@\w+', '[USER]', text)
            text = re.sub(r'\s+', ' ', text).strip()
            cleaned.append(text)

        encoded = self.tokenizer(
            cleaned,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return encoded

    def decode(self, token_ids: torch.Tensor) -> List[str]:
        return self.tokenizer.batch_decode(token_ids, skip_special_tokens=True)


class MentalHealthDetector:
    """
    High-level inference interface for mental health detection.
    Combines preprocessing, model inference, and postprocessing.
    """

    def __init__(
        self,
        model_path: str,
        model_name: str = "bert",
        task: str = "depression",
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.task = task
        self.preprocessor = NLPPreprocessor(model_name)
        self.model = MentalHealthClassifier(model_name=model_name, task=task)

        # Load trained weights if path exists
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            if "model_state_dict" in checkpoint:
                self.model.load_state_dict(checkpoint["model_state_dict"])
            else:
                self.model.load_state_dict(checkpoint)
            logger.info(f"Loaded model from {model_path}")
        except FileNotFoundError:
            logger.warning(f"No checkpoint found at {model_path}. Using pretrained weights.")

        self.model.to(self.device)
        self.model.eval()

    def predict(
        self,
        texts: List[str],
        return_probabilities: bool = True,
    ) -> List[Dict]:
        """
        Run inference on input texts.

        Args:
            texts: List of input strings
            return_probabilities: Whether to return class probabilities

        Returns:
            List of prediction dicts with label, confidence, and probabilities
        """
        encoded = self.preprocessor.preprocess(texts)
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = self.model(**encoded)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
            predictions = torch.argmax(probabilities, dim=-1)

        results = []
        labels = MentalHealthClassifier.TASK_LABELS.get(self.task, [])

        for i, (pred, probs) in enumerate(zip(predictions, probabilities)):
            pred_idx = pred.item()
            result = {
                "text_preview": texts[i][:100] + "..." if len(texts[i]) > 100 else texts[i],
                "predicted_label": labels[pred_idx] if labels else str(pred_idx),
                "predicted_index": pred_idx,
                "confidence": probs[pred_idx].item(),
            }
            if return_probabilities:
                result["probabilities"] = {
                    label: round(probs[j].item(), 4)
                    for j, label in enumerate(labels)
                }
            results.append(result)

        return results

    def predict_single(self, text: str) -> Dict:
        """Convenience method for single text prediction."""
        return self.predict([text])[0]

    def batch_predict(
        self,
        texts: List[str],
        batch_size: int = 32,
    ) -> List[Dict]:
        """Process large datasets in batches."""
        all_results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            results = self.predict(batch)
            all_results.extend(results)
        return all_results


class MultiTaskMentalHealthModel(nn.Module):
    """
    Multi-task model for simultaneous prediction across all mental health tasks.
    Shares encoder, has task-specific classification heads.
    """

    def __init__(self, base_model_name: str = "bert"):
        super().__init__()
        hf_model_name = MentalHealthClassifier.SUPPORTED_MODELS.get(
            base_model_name, base_model_name
        )
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(hf_model_name)
        hidden_size = self.encoder.config.hidden_size

        # Task-specific heads
        self.heads = nn.ModuleDict({
            "depression": nn.Linear(hidden_size, 4),
            "suicide_risk": nn.Linear(hidden_size, 4),
            "anxiety": nn.Linear(hidden_size, 4),
            "ptsd": nn.Linear(hidden_size, 2),
        })
        self.dropout = nn.Dropout(0.3)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        task: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:

        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        cls_embedding = self.dropout(cls_embedding)

        if task:
            return {task: self.heads[task](cls_embedding)}

        return {
            task_name: head(cls_embedding)
            for task_name, head in self.heads.items()
        }

    def get_all_predictions(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Dict[str, Dict]:
        """Return softmax probabilities for all tasks."""
        logits_dict = self.forward(input_ids, attention_mask)
        return {
            task: torch.softmax(logits, dim=-1)
            for task, logits in logits_dict.items()
        }


class NLPTrainer:
    """Training pipeline for NLP mental health models with MLflow tracking."""

    def __init__(
        self,
        model: MentalHealthClassifier,
        preprocessor: NLPPreprocessor,
        config: Dict,
        mlflow_experiment: str = "nlp_mental_health",
    ):
        self.model = model
        self.preprocessor = preprocessor
        self.config = config
        self.mlflow_experiment = mlflow_experiment

    def prepare_dataset(
        self,
        texts: List[str],
        labels: List[int],
        val_split: float = 0.2,
    ) -> Tuple[Dataset, Dataset]:
        """Convert raw data to HuggingFace Dataset format."""
        from sklearn.model_selection import train_test_split

        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, labels, test_size=val_split, stratify=labels, random_state=42
        )

        def tokenize_function(examples):
            return self.preprocessor.tokenizer(
                examples["text"],
                padding="max_length",
                truncation=True,
                max_length=self.preprocessor.max_length,
            )

        train_dataset = Dataset.from_dict({"text": train_texts, "label": train_labels})
        val_dataset = Dataset.from_dict({"text": val_texts, "label": val_labels})

        train_dataset = train_dataset.map(tokenize_function, batched=True)
        val_dataset = val_dataset.map(tokenize_function, batched=True)

        return train_dataset, val_dataset

    def compute_metrics(self, eval_pred) -> Dict[str, float]:
        """Compute classification metrics."""
        from sklearn.metrics import (
            accuracy_score, precision_recall_fscore_support, roc_auc_score
        )

        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()

        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, predictions, average="weighted", zero_division=0
        )
        accuracy = accuracy_score(labels, predictions)

        metrics = {
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

        try:
            if probs.shape[1] == 2:
                auc = roc_auc_score(labels, probs[:, 1])
            else:
                auc = roc_auc_score(labels, probs, multi_class="ovr", average="weighted")
            metrics["roc_auc"] = round(auc, 4)
        except Exception:
            pass

        return metrics

    def train(
        self,
        train_dataset: Dataset,
        val_dataset: Dataset,
        output_dir: str = "models/nlp",
    ) -> None:
        """Run training with MLflow experiment tracking."""
        mlflow.set_experiment(self.mlflow_experiment)

        with mlflow.start_run():
            mlflow.log_params(self.config)

            training_args = TrainingArguments(
                output_dir=output_dir,
                num_train_epochs=self.config.get("epochs", 10),
                per_device_train_batch_size=self.config.get("batch_size", 16),
                per_device_eval_batch_size=self.config.get("batch_size", 16),
                warmup_ratio=0.1,
                weight_decay=0.01,
                learning_rate=self.config.get("learning_rate", 2e-5),
                logging_dir=f"{output_dir}/logs",
                logging_steps=50,
                evaluation_strategy="epoch",
                save_strategy="epoch",
                load_best_model_at_end=True,
                metric_for_best_model="f1",
                report_to="mlflow",
                fp16=torch.cuda.is_available(),
            )

            trainer = Trainer(
                model=self.model.model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                compute_metrics=self.compute_metrics,
                callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
            )

            logger.info("Starting NLP training...")
            train_result = trainer.train()
            metrics = trainer.evaluate()

            # Log final metrics
            mlflow.log_metrics(metrics)
            trainer.save_model(output_dir)

            logger.info(f"Training complete. Metrics: {metrics}")
            return metrics
