#!/usr/bin/env python3
"""
Generate sample datasets for testing and development.
All data is synthetic — no real patient data.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from loguru import logger


def generate_mental_health_dataset(n_samples: int = 1000, output_path: str = "data/sample/mental_health.csv"):
    """Generate synthetic mental health text dataset."""
    np.random.seed(42)

    templates = {
        0: [  # no_depression
            "I had a wonderful day with family and friends.",
            "Feeling motivated and excited about my projects.",
            "Life is good and I am grateful for everything.",
        ],
        1: [  # mild
            "Feeling a bit tired lately but still managing well.",
            "Some stress at work but nothing I cannot handle.",
            "A few rough days but overall okay.",
        ],
        2: [  # moderate
            "I have been struggling to find motivation for weeks.",
            "Cannot sleep properly and feel tired all the time.",
            "Everything feels heavy and I do not enjoy things anymore.",
        ],
        3: [  # severe
            "Complete hopelessness. I see no way out of this darkness.",
            "Cannot function. The depression is overwhelming everything.",
            "Nothing matters anymore. I feel completely empty inside.",
        ]
    }

    texts, labels = [], []
    per_class = n_samples // len(templates)

    for label, examples in templates.items():
        for _ in range(per_class):
            base = examples[np.random.randint(len(examples))]
            texts.append(base)
            labels.append(label)

    indices = np.random.permutation(len(texts))
    df = pd.DataFrame({
        "text": [texts[i] for i in indices],
        "label": [labels[i] for i in indices],
        "label_name": [["no_depression", "mild", "moderate", "severe"][labels[i]] for i in indices],
    })

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Mental health dataset saved: {output_path} ({len(df)} rows)")
    return df


def generate_clinical_dataset(n_samples: int = 2000, output_path: str = "data/sample/clinical_data.csv"):
    """Generate synthetic EHR/clinical dataset."""
    np.random.seed(42)
    n = n_samples

    df = pd.DataFrame({
        "patient_id": [f"PT-{i:06d}" for i in range(n)],
        "age": np.random.normal(60, 15, n).clip(18, 100).astype(int),
        "gender": np.random.choice(["M", "F"], n),
        "bmi": np.random.normal(27, 5, n).clip(15, 50).round(1),
        "heart_rate": np.random.normal(80, 20, n).clip(40, 180).astype(int),
        "blood_pressure_sys": np.random.normal(120, 20, n).clip(70, 200).astype(int),
        "blood_pressure_dia": np.random.normal(80, 15, n).clip(40, 130).astype(int),
        "temperature": np.random.normal(37.0, 0.8, n).clip(35, 42).round(1),
        "spo2": np.random.normal(97, 3, n).clip(80, 100).astype(int),
        "respiratory_rate": np.random.normal(16, 4, n).clip(8, 40).astype(int),
        "wbc": np.random.lognormal(2.1, 0.3, n).clip(1, 30).round(1),
        "rbc": np.random.normal(4.5, 0.7, n).clip(2, 7).round(2),
        "hemoglobin": np.random.normal(13, 2, n).clip(5, 20).round(1),
        "hematocrit": np.random.normal(40, 6, n).clip(15, 60).astype(int),
        "platelets": np.random.normal(250, 80, n).clip(50, 600).astype(int),
        "glucose": np.random.normal(100, 30, n).clip(50, 400).astype(int),
        "creatinine": np.random.lognormal(0.05, 0.5, n).clip(0.3, 10).round(2),
        "bun": np.random.lognormal(3.0, 0.5, n).clip(5, 100).astype(int),
        "sodium": np.random.normal(140, 5, n).clip(120, 160).astype(int),
        "potassium": np.random.normal(4.0, 0.6, n).clip(2.5, 7).round(1),
        "lactate": np.random.lognormal(0.0, 0.6, n).clip(0.5, 15).round(1),
    })

    # Realistic sepsis labels based on clinical criteria
    risk = (
        (df["heart_rate"] > 90).astype(float) * 0.25 +
        (df["temperature"] > 38.3).astype(float) * 0.20 +
        (df["wbc"] > 12).astype(float) * 0.15 +
        (df["lactate"] > 2.0).astype(float) * 0.40 +
        (df["respiratory_rate"] > 20).astype(float) * 0.20 +
        (df["spo2"] < 94).astype(float) * 0.35 +
        np.random.normal(0, 0.08, n)
    ).clip(0, 1)
    df["sepsis_label"] = (risk > 0.65).astype(int)

    readmit_risk = (
        (df["age"] > 70).astype(float) * 0.3 +
        (df["creatinine"] > 2.0).astype(float) * 0.25 +
        np.random.normal(0, 0.1, n)
    ).clip(0, 1)
    df["readmission_label"] = (readmit_risk > 0.55).astype(int)

    df["label"] = df["sepsis_label"]  # Default label

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Clinical dataset saved: {output_path} ({len(df)} rows)")
    logger.info(f"Sepsis rate: {df['sepsis_label'].mean():.1%}, Readmission rate: {df['readmission_label'].mean():.1%}")
    return df


def generate_all_samples():
    """Generate all sample datasets."""
    logger.info("Generating sample datasets...")
    generate_mental_health_dataset(1000, "data/sample/mental_health.csv")
    generate_clinical_dataset(2000, "data/sample/clinical_data.csv")
    logger.info("All sample datasets generated.")


if __name__ == "__main__":
    generate_all_samples()
