"""
src/train_model.py
Trains a Random Forest classifier on structured EHR features.
Evaluates model and saves it to outputs/random_forest_model.pkl
"""

import pandas as pd
import numpy as np
import os
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score
)
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns


FEATURE_COLS = [
    "age",
    "prior_visits_12mo",
    "num_diagnosis_codes",
    "heart_rate",
    "bp_systolic",
    "bp_diastolic",
    "temperature",
    "o2_saturation",
    "high_hr_flag",
    "low_o2_flag",
    "high_temp_flag",
    "low_bp_flag",
    "vitals_risk_score",
    "note_word_count",
]

TARGET_COL = "urgency_encoded"
LABEL_NAMES = ["Low", "Moderate", "High"]


def load_processed(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Keep only feature columns that exist in this dataset
    available = [c for c in FEATURE_COLS if c in df.columns]
    missing = set(FEATURE_COLS) - set(available)
    if missing:
        print(f"Warning: missing features {missing}, they will be skipped")
    return df, available


def train(df: pd.DataFrame, feature_cols: list):
    X = df[feature_cols]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples")

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test


def evaluate(model, X_test, y_test, feature_cols: list):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=LABEL_NAMES))

    # AUC (one-vs-rest for multiclass)
    auc = roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted")
    print(f"Weighted AUC (OvR): {auc:.4f}")

    # Confusion matrix plot
    os.makedirs("outputs", exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES)
    plt.title("Random Forest — Confusion Matrix")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=150)
    plt.close()
    print("Saved confusion matrix -> outputs/confusion_matrix.png")

    # Feature importance plot
    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=True)
    plt.figure(figsize=(7, 5))
    importances.plot(kind="barh", color="#1D9E75")
    plt.title("Feature Importances — Random Forest")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png", dpi=150)
    plt.close()
    print("Saved feature importance -> outputs/feature_importance.png")

    return acc, auc


def save_model(model, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"Model saved -> {path}")


if __name__ == "__main__":
    df, feature_cols = load_processed("data/processed/clinical_notes_processed.csv")
    model, X_train, X_test, y_train, y_test = train(df, feature_cols)
    evaluate(model, X_test, y_test, feature_cols)
    save_model(model, "outputs/random_forest_model.pkl")
