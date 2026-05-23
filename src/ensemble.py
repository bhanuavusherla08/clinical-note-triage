"""
src/ensemble.py
Combines Random Forest probability scores with LLM classification
into a final weighted ensemble urgency prediction.

RF weight: 0.6  (structured EHR features — high precision)
LLM weight: 0.4 (unstructured note context — high recall on edge cases)
"""

import pandas as pd
import numpy as np
import joblib
import os

LABEL_MAP = {"Low": 0, "Moderate": 1, "High": 2}
LABEL_NAMES = ["Low", "Moderate", "High"]
RF_WEIGHT = 0.6
LLM_WEIGHT = 0.4

FEATURE_COLS = [
    "age", "prior_visits_12mo", "num_diagnosis_codes",
    "heart_rate", "bp_systolic", "bp_diastolic",
    "temperature", "o2_saturation",
    "high_hr_flag", "low_o2_flag", "high_temp_flag", "low_bp_flag",
    "vitals_risk_score", "note_word_count",
]


def llm_to_proba(llm_label: str) -> np.ndarray:
    """
    Converts a hard LLM label into a soft probability vector.
    E.g. "High" -> [0.05, 0.15, 0.80]
    """
    soft_map = {
        "Low":      np.array([0.85, 0.12, 0.03]),
        "Moderate": np.array([0.12, 0.76, 0.12]),
        "High":     np.array([0.03, 0.15, 0.82]),
        "Unknown":  np.array([0.33, 0.34, 0.33]),
    }
    return soft_map.get(llm_label, soft_map["Unknown"])


def ensemble_predict(df: pd.DataFrame, model_path: str = "outputs/random_forest_model.pkl") -> pd.DataFrame:
    """
    Takes a dataframe that has both structured features and 'llm_urgency' column.
    Returns the dataframe with added ensemble prediction columns.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Run train_model.py first.")

    model = joblib.load(model_path)
    available_features = [c for c in FEATURE_COLS if c in df.columns]

    # RF probabilities
    rf_proba = model.predict_proba(df[available_features])  # shape (n, 3)

    # LLM probabilities
    llm_proba = np.vstack(df["llm_urgency"].apply(llm_to_proba).values)  # shape (n, 3)

    # Weighted ensemble
    ensemble_proba = RF_WEIGHT * rf_proba + LLM_WEIGHT * llm_proba

    # Final prediction
    ensemble_pred_idx = np.argmax(ensemble_proba, axis=1)
    ensemble_pred_label = [LABEL_NAMES[i] for i in ensemble_pred_idx]

    df = df.copy()
    df["rf_urgency"] = [LABEL_NAMES[i] for i in np.argmax(rf_proba, axis=1)]
    df["ensemble_urgency"] = ensemble_pred_label
    df["ensemble_confidence"] = ensemble_proba.max(axis=1).round(3)
    df["prob_low"] = ensemble_proba[:, 0].round(3)
    df["prob_moderate"] = ensemble_proba[:, 1].round(3)
    df["prob_high"] = ensemble_proba[:, 2].round(3)

    return df


if __name__ == "__main__":
    import sys
    # Quick test with processed data (needs llm_urgency column pre-added)
    df = pd.read_csv("data/processed/clinical_notes_processed.csv")

    # Simulate LLM labels using actual labels for testing purposes
    df["llm_urgency"] = df["urgency_label"]

    result = ensemble_predict(df)

    from sklearn.metrics import accuracy_score
    acc = accuracy_score(result["urgency_label"], result["ensemble_urgency"])
    print(f"Ensemble accuracy (simulated LLM): {acc:.4f}")
    print(result[["patient_id", "urgency_label", "rf_urgency", "llm_urgency", "ensemble_urgency", "ensemble_confidence"]].head(10))

    os.makedirs("outputs", exist_ok=True)
    result.to_csv("outputs/ensemble_predictions.csv", index=False)
    print("Saved -> outputs/ensemble_predictions.csv")
