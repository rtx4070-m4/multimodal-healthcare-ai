"""
Multimodal Fusion Module
Combines NLP, Computer Vision, and Predictive Analytics outputs
to generate a holistic Patient Risk Score.
Uses attention-based fusion with multimodal transformers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
from loguru import logger


class CrossModalAttention(nn.Module):
    """
    Cross-modal attention mechanism for fusing modality-specific embeddings.
    Each modality attends to all other modalities.
    """

    def __init__(self, embed_dim: int = 256, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            query: Primary modality [batch, seq, dim]
            key_value: Context from other modalities [batch, seq, dim]
        """
        # Cross-modal attention
        attended, attn_weights = self.attention(query, key_value, key_value)
        query = self.norm(query + self.dropout(attended))

        # Feed-forward
        ffn_out = self.ffn(query)
        query = self.norm2(query + self.dropout(ffn_out))

        return query, attn_weights


class ModalityProjection(nn.Module):
    """Projects each modality embedding to a common dimension."""

    def __init__(self, input_dims: Dict[str, int], output_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.projections = nn.ModuleDict({
            modality: nn.Sequential(
                nn.Linear(in_dim, output_dim * 2),
                nn.LayerNorm(output_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(output_dim * 2, output_dim),
                nn.LayerNorm(output_dim),
            )
            for modality, in_dim in input_dims.items()
        })

    def forward(self, embeddings: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {
            modality: self.projections[modality](emb)
            for modality, emb in embeddings.items()
            if modality in self.projections
        }


class MultimodalFusionTransformer(nn.Module):
    """
    Attention-based multimodal fusion transformer.
    Fuses NLP, CV, and clinical modalities for patient risk scoring.
    """

    def __init__(
        self,
        nlp_dim: int = 768,
        cv_dim: int = 2048,
        clinical_dim: int = 64,
        fusion_dim: int = 256,
        num_heads: int = 8,
        num_fusion_layers: int = 3,
        dropout: float = 0.1,
        num_risk_classes: int = 4,
    ):
        super().__init__()

        self.modalities = ["nlp", "cv", "clinical"]

        # Project each modality to common dimension
        self.projector = ModalityProjection(
            input_dims={
                "nlp": nlp_dim,
                "cv": cv_dim,
                "clinical": clinical_dim,
            },
            output_dim=fusion_dim,
            dropout=dropout,
        )

        # Learnable modality-specific position embeddings
        self.modality_embeddings = nn.ParameterDict({
            modality: nn.Parameter(torch.randn(1, 1, fusion_dim) * 0.02)
            for modality in self.modalities
        })

        # Cross-modal attention layers
        self.cross_attention_layers = nn.ModuleList([
            CrossModalAttention(fusion_dim, num_heads, dropout)
            for _ in range(num_fusion_layers)
        ])

        # Self-attention for final fusion
        self.self_attention = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=fusion_dim,
                nhead=num_heads,
                dim_feedforward=fusion_dim * 4,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            ),
            num_layers=2,
        )

        # Modality availability gate (handles missing modalities)
        self.availability_gate = nn.Sequential(
            nn.Linear(len(self.modalities), len(self.modalities)),
            nn.Sigmoid(),
        )

        # Final risk classification head
        self.risk_classifier = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_risk_classes),
        )

        # Continuous risk score head
        self.risk_scorer = nn.Sequential(
            nn.Linear(fusion_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

        logger.info(
            f"MultimodalFusionTransformer initialized: "
            f"nlp_dim={nlp_dim}, cv_dim={cv_dim}, clinical_dim={clinical_dim}"
        )

    def forward(
        self,
        nlp_embedding: Optional[torch.Tensor] = None,
        cv_embedding: Optional[torch.Tensor] = None,
        clinical_embedding: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            nlp_embedding: Text/NLP features [batch, nlp_dim]
            cv_embedding: Image/CV features [batch, cv_dim]
            clinical_embedding: Clinical/EHR features [batch, clinical_dim]

        Returns:
            Dict with risk_class_logits, risk_score, attention_weights
        """
        batch_size = self._get_batch_size(nlp_embedding, cv_embedding, clinical_embedding)
        device = self._get_device(nlp_embedding, cv_embedding, clinical_embedding)

        # Build availability mask
        available = {
            "nlp": nlp_embedding is not None,
            "cv": cv_embedding is not None,
            "clinical": clinical_embedding is not None,
        }

        # Use zero embeddings for missing modalities
        embeddings = {}
        if nlp_embedding is not None:
            embeddings["nlp"] = nlp_embedding
        else:
            embeddings["nlp"] = torch.zeros(batch_size, 768, device=device)

        if cv_embedding is not None:
            embeddings["cv"] = cv_embedding
        else:
            embeddings["cv"] = torch.zeros(batch_size, 2048, device=device)

        if clinical_embedding is not None:
            embeddings["clinical"] = clinical_embedding
        else:
            embeddings["clinical"] = torch.zeros(batch_size, 64, device=device)

        # Project to common dimension
        projected = self.projector(embeddings)

        # Add modality position embeddings
        tokens = []
        for modality in self.modalities:
            token = projected[modality].unsqueeze(1) + self.modality_embeddings[modality]
            tokens.append(token)

        # Stack tokens [batch, num_modalities, fusion_dim]
        multimodal_sequence = torch.cat(tokens, dim=1)

        # Cross-modal attention
        all_attention_weights = []
        fused = multimodal_sequence
        for layer in self.cross_attention_layers:
            fused_out = []
            for i in range(len(self.modalities)):
                q = fused[:, i:i+1, :]
                kv = torch.cat([fused[:, :i, :], fused[:, i+1:, :]], dim=1)
                if kv.shape[1] > 0:
                    attended, attn = layer(q, kv)
                    fused_out.append(attended)
                    all_attention_weights.append(attn)
                else:
                    fused_out.append(q)
            fused = torch.cat(fused_out, dim=1)

        # Self-attention fusion
        fused = self.self_attention(fused)

        # Aggregate across modalities (weighted by availability)
        availability_vector = torch.tensor(
            [float(available[m]) for m in self.modalities],
            device=device,
        ).unsqueeze(0).expand(batch_size, -1)

        gate_weights = self.availability_gate(availability_vector)
        gate_weights = gate_weights.unsqueeze(-1)  # [batch, num_modalities, 1]

        # Weighted pooling
        fused_representation = (fused * gate_weights).sum(dim=1) / (gate_weights.sum(dim=1) + 1e-8)

        # Risk predictions
        risk_class_logits = self.risk_classifier(fused_representation)
        risk_score = self.risk_scorer(fused_representation)

        return {
            "risk_class_logits": risk_class_logits,
            "risk_score": risk_score,
            "fused_representation": fused_representation,
            "attention_weights": all_attention_weights[-1] if all_attention_weights else None,
        }

    def _get_batch_size(self, *tensors) -> int:
        for t in tensors:
            if t is not None:
                return t.shape[0]
        raise ValueError("At least one embedding must be provided.")

    def _get_device(self, *tensors) -> torch.device:
        for t in tensors:
            if t is not None:
                return t.device
        return torch.device("cpu")


class PatientRiskScorer:
    """
    High-level patient risk scoring system.
    Orchestrates all three modalities and returns the final risk score.
    """

    RISK_LABELS = ["low", "medium", "high", "critical"]

    RISK_THRESHOLDS = {
        "low": 0.25,
        "medium": 0.50,
        "high": 0.75,
        "critical": 1.0,
    }

    def __init__(
        self,
        nlp_detector=None,
        cv_diagnostic=None,
        clinical_predictor=None,
        fusion_model_path: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.nlp_detector = nlp_detector
        self.cv_diagnostic = cv_diagnostic
        self.clinical_predictor = clinical_predictor

        # Initialize fusion model
        self.fusion_model = MultimodalFusionTransformer().to(self.device)

        if fusion_model_path:
            try:
                state = torch.load(fusion_model_path, map_location=self.device)
                self.fusion_model.load_state_dict(
                    state.get("model_state_dict", state)
                )
                logger.info(f"Loaded fusion model from {fusion_model_path}")
            except FileNotFoundError:
                logger.warning(f"No fusion model at {fusion_model_path}. Using random weights.")

        self.fusion_model.eval()

    def compute_patient_risk(
        self,
        text_input: Optional[str] = None,
        image_input=None,
        clinical_data=None,
        return_explanations: bool = True,
    ) -> Dict:
        """
        Compute holistic patient risk score from available modalities.

        Args:
            text_input: Patient notes/text
            image_input: Medical image (path or array)
            clinical_data: EHR/clinical features (DataFrame)
            return_explanations: Include per-modality explanations

        Returns:
            Comprehensive risk assessment dict
        """
        result = {
            "modalities_used": [],
            "modality_scores": {},
            "patient_risk_score": None,
            "risk_level": None,
            "risk_class": None,
            "explanations": {},
            "recommendations": [],
        }

        nlp_embedding = None
        cv_embedding = None
        clinical_embedding = None

        # --- NLP Module ---
        if text_input and self.nlp_detector:
            try:
                nlp_result = self.nlp_detector.predict_single(text_input)
                result["modalities_used"].append("nlp")
                result["modality_scores"]["mental_health"] = nlp_result

                # Extract embedding for fusion
                encoded = self.nlp_detector.preprocessor.preprocess([text_input])
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                nlp_embedding = self.nlp_detector.model.get_embeddings(**encoded)

                if return_explanations:
                    result["explanations"]["nlp"] = {
                        "model": "BERT/BioBERT",
                        "prediction": nlp_result.get("predicted_label"),
                        "confidence": nlp_result.get("confidence"),
                    }
            except Exception as e:
                logger.error(f"NLP module failed: {e}")
                result["modality_scores"]["mental_health"] = {"error": str(e)}

        # --- Computer Vision Module ---
        if image_input is not None and self.cv_diagnostic:
            try:
                cv_result = self.cv_diagnostic.analyze_image(image_input)
                result["modalities_used"].append("cv")
                result["modality_scores"]["imaging"] = cv_result

                # Extract embedding for fusion
                preprocessed = self.cv_diagnostic.preprocessor.preprocess_array(
                    image_input if isinstance(image_input, np.ndarray) else
                    np.zeros((224, 224, 3), dtype=np.uint8)
                ).to(self.device)
                cv_embedding = self.cv_diagnostic.classifier.get_features(preprocessed)

                if return_explanations:
                    result["explanations"]["cv"] = {
                        "model": "ResNet50",
                        "prediction": cv_result.get("predicted_class"),
                        "confidence": cv_result.get("confidence"),
                        "gradcam_available": cv_result.get("has_visualization", False),
                    }
            except Exception as e:
                logger.error(f"CV module failed: {e}")
                result["modality_scores"]["imaging"] = {"error": str(e)}

        # --- Clinical Module ---
        if clinical_data is not None and self.clinical_predictor:
            try:
                clinical_result = self.clinical_predictor.predict(clinical_data)
                result["modalities_used"].append("clinical")
                result["modality_scores"]["clinical"] = clinical_result

                # Extract embedding for fusion
                X_processed = self.clinical_predictor.processor.transform(clinical_data)
                clinical_embedding = torch.FloatTensor(X_processed).to(self.device)

                if return_explanations:
                    result["explanations"]["clinical"] = {
                        "model": "XGBoost",
                        "sepsis_probability": clinical_result.get("sepsis_probabilities", [None])[0],
                        "risk_level": clinical_result.get("risk_levels", [None])[0],
                    }
            except Exception as e:
                logger.error(f"Clinical module failed: {e}")
                result["modality_scores"]["clinical"] = {"error": str(e)}

        # --- Multimodal Fusion ---
        if result["modalities_used"]:
            with torch.no_grad():
                fusion_output = self.fusion_model(
                    nlp_embedding=nlp_embedding,
                    cv_embedding=cv_embedding,
                    clinical_embedding=clinical_embedding,
                )

            risk_score = fusion_output["risk_score"].item()
            risk_class_probs = torch.softmax(
                fusion_output["risk_class_logits"], dim=-1
            )[0].tolist()

            risk_class_idx = int(torch.argmax(
                fusion_output["risk_class_logits"], dim=-1
            ).item())

            result["patient_risk_score"] = round(risk_score, 4)
            result["risk_class"] = self.RISK_LABELS[risk_class_idx]
            result["risk_class_probabilities"] = {
                label: round(prob, 4)
                for label, prob in zip(self.RISK_LABELS, risk_class_probs)
            }

            # Risk level from score
            for level, threshold in self.RISK_THRESHOLDS.items():
                if risk_score <= threshold:
                    result["risk_level"] = level
                    break

            # Recommendations
            result["recommendations"] = self._generate_recommendations(
                risk_score, result["modality_scores"]
            )

        return result

    def _generate_recommendations(
        self,
        risk_score: float,
        modality_scores: Dict,
    ) -> List[str]:
        """Generate clinical recommendations based on risk scores."""
        recommendations = []

        if risk_score > 0.75:
            recommendations.append("URGENT: Immediate clinical assessment required")
            recommendations.append("Consider ICU admission and intensive monitoring")

        elif risk_score > 0.50:
            recommendations.append("HIGH PRIORITY: Expedited clinical review recommended")
            recommendations.append("Increase monitoring frequency for vital signs")

        elif risk_score > 0.25:
            recommendations.append("MODERATE: Schedule follow-up within 24-48 hours")
            recommendations.append("Continue standard monitoring protocols")

        else:
            recommendations.append("LOW RISK: Routine follow-up as scheduled")

        # Modality-specific recommendations
        sepsis_proba = (
            modality_scores.get("clinical", {}).get("sepsis_probabilities", [None])[0]
            if isinstance(modality_scores.get("clinical", {}).get("sepsis_probabilities"), list)
            else None
        )
        if sepsis_proba and sepsis_proba > 0.6:
            recommendations.append("Sepsis protocol: Draw blood cultures, consider antibiotics")

        mental_health = modality_scores.get("mental_health", {})
        if mental_health.get("predicted_label") in ["high", "severe"]:
            recommendations.append("Mental health: Psychiatric consultation recommended")

        imaging = modality_scores.get("imaging", {})
        if imaging.get("predicted_class") == "malignant":
            recommendations.append("Imaging: Oncology referral for malignancy follow-up")

        return recommendations
