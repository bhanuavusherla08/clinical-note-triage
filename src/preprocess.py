"""
src/preprocess.py
Loads raw clinical notes, cleans data, engineers features,
and saves a processed dataset ready for modeling.
"""

import pandas as pd
import numpy as np
import os


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} records from {path}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    # Drop rows missing critical fields
    required = ["patient_id", "clinical_note", "urgency_label"]
    before = len(df)
    df = df.dropna(subset=required)
    print(f"Dropped {before - len(df)} rows with missing critical fields")

    # Strip whitespace from text
    df["clinical_note"] = df["clinical_note"].str.strip()

    # Cap outlier vitals
    df["heart_rate"] = df["heart_rate"].clip(30, 200)
    df["o2_saturation"] = df["o2_saturation"].clip(50, 100)
    df["temperature"] = df["temperature"].clip(34.0, 42.0)

    # Fill missing numeric vitals with median
    numeric_cols = ["heart_rate", "bp_systolic", "bp_diastolic", "temperature", "o2_saturation", "prior_visits_12mo", "num_diagnosis_codes"]
    for col in numeric_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    # Encode urgency label
    label_map = {"Low": 0, "Moderate": 1, "High": 2}
    df["urgency_encoded"] = df["urgency_label"].map(label_map)

    # Vitals-based risk flags
    df["high_hr_flag"] = (df["heart_rate"] > 110).astype(int)
    df["low_o2_flag"] = (df["o2_saturation"] < 94).astype(int)
    df["high_temp_flag"] = (df["temperature"] > 38.5).astype(int)
    df["low_bp_flag"] = (df["bp_systolic"] < 90).astype(int)

    # Composite vitals risk score (0-4)
    df["vitals_risk_score"] = (
        df["high_hr_flag"] +
        df["low_o2_flag"] +
        df["high_temp_flag"] +
        df["low_bp_flag"]
    )

    # Encode department and visit type
    df = pd.get_dummies(df, columns=["department", "visit_type"], drop_first=False)

    # Note length as a proxy feature (longer notes often = more complex cases)
    df["note_word_count"] = df["clinical_note"].apply(lambda x: len(str(x).split()))

    return df


def save_processed(df: pd.DataFrame, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved processed data -> {path}")


if __name__ == "__main__":
    df = load_data("data/raw/clinical_notes.csv")
    df = clean_data(df)
    df = engineer_features(df)
    save_processed(df, "data/processed/clinical_notes_processed.csv")
    print("\nFeature columns:", [c for c in df.columns if c not in ["patient_id", "clinical_note", "urgency_label"]])
