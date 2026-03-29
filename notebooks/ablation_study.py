#!/usr/bin/env python3
"""
Ablation Study — Multimodal Fusion Architecture
Tests which components contribute most to performance.
Run: python notebooks/ablation_study.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch
from loguru import logger


def run_ablation_study():
    """Run ablation study on the multimodal fusion architecture."""
    from src.multimodal.fusion_model import MultimodalFusionTransformer

    results = []
    np.random.seed(42)
    torch.manual_seed(42)
    n = 200

    # Synthetic embeddings and labels
    nlp_emb = torch.randn(n, 768)
    cv_emb = torch.randn(n, 2048)
    clin_emb = torch.randn(n, 64)
    true_scores = torch.rand(n, 1)

    def evaluate_config(name, **kwargs):
        model = MultimodalFusionTransformer(**kwargs)
        model.eval()

        from src.utils.helpers import count_parameters
        n_params = count_parameters(model)

        with torch.no_grad():
            out = model(nlp_embedding=nlp_emb, cv_embedding=cv_emb, clinical_embedding=clin_emb)

        pred_scores = out["risk_score"]
        mse = torch.nn.functional.mse_loss(pred_scores, true_scores).item()

        result = {
            "config": name,
            "n_parameters": n_params,
            "mse_random": round(mse, 6),
            "score_mean": round(pred_scores.mean().item(), 4),
            "score_std": round(pred_scores.std().item(), 4),
        }
        logger.info(f"  {name}: params={n_params:,}, mse={mse:.6f}")
        return result

    logger.info("Running ablation study on multimodal fusion architecture...")

    # Baseline
    results.append(evaluate_config(
        "Baseline (full model)",
        nlp_dim=768, cv_dim=2048, clinical_dim=64,
        fusion_dim=256, num_heads=8, num_fusion_layers=3,
    ))

    # Fewer fusion layers
    results.append(evaluate_config(
        "1 fusion layer",
        nlp_dim=768, cv_dim=2048, clinical_dim=64,
        fusion_dim=256, num_heads=8, num_fusion_layers=1,
    ))

    results.append(evaluate_config(
        "2 fusion layers",
        nlp_dim=768, cv_dim=2048, clinical_dim=64,
        fusion_dim=256, num_heads=8, num_fusion_layers=2,
    ))

    # Smaller fusion dimension
    results.append(evaluate_config(
        "fusion_dim=128",
        nlp_dim=768, cv_dim=2048, clinical_dim=64,
        fusion_dim=128, num_heads=4, num_fusion_layers=3,
    ))

    results.append(evaluate_config(
        "fusion_dim=512",
        nlp_dim=768, cv_dim=2048, clinical_dim=64,
        fusion_dim=512, num_heads=8, num_fusion_layers=3,
    ))

    # Fewer attention heads
    results.append(evaluate_config(
        "4 attention heads",
        nlp_dim=768, cv_dim=2048, clinical_dim=64,
        fusion_dim=256, num_heads=4, num_fusion_layers=3,
    ))

    df = pd.DataFrame(results)
    logger.info(f"\n{'='*60}")
    logger.info("ABLATION STUDY RESULTS")
    logger.info(f"{'='*60}")
    logger.info(df.to_string(index=False))

    # Save results
    output_path = Path("experiments/ablation_results.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"\nResults saved to {output_path}")

    return df


if __name__ == "__main__":
    run_ablation_study()
