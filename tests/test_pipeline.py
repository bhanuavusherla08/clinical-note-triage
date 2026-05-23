"""
tests/test_pipeline.py
Basic unit tests for preprocessing and ensemble logic.
Run with: pytest tests/
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
import pandas as pd
import numpy as np
from src.preprocess import clean_data, engineer_features
from src.ensemble import llm_to_proba


# --- Sample data fixture ---
@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "patient_id": ["PT001", "PT002", "PT003"],
        "age": [45, 72, 30],
        "department": ["Emergency", "Cardiology", "General Medicine"],
        "visit_type": ["Inpatient", "Emergency", "Outpatient"],
        "prior_visits_12mo": [2, 8, 0],
        "num_diagnosis_codes": [3, 6, 1],
        "heart_rate": [88, 125, 70],
        "bp_systolic": [130, 85, 118],
        "bp_diastolic": [82, 55, 75],
        "temperature": [37.1, 39.2, 36.8],
        "o2_saturation": [98, 91, 99],
        "clinical_note": [
            "Routine follow-up. Vitals stable.",
            "Acute chest pain. EKG changes. Troponin elevated.",
            "Annual wellness visit. No complaints.",
        ],
        "urgency_label": ["Low", "High", "Low"],
    })


class TestPreprocess:
    def test_clean_data_drops_missing(self, sample_df):
        sample_df.loc[0, "clinical_note"] = None
        cleaned = clean_data(sample_df)
        assert len(cleaned) == 2

    def test_clean_data_clips_heart_rate(self, sample_df):
        sample_df.loc[0, "heart_rate"] = 999
        cleaned = clean_data(sample_df)
        assert cleaned["heart_rate"].max() <= 200

    def test_engineer_features_creates_flags(self, sample_df):
        cleaned = clean_data(sample_df)
        featured = engineer_features(cleaned)
        for col in ["high_hr_flag", "low_o2_flag", "high_temp_flag", "low_bp_flag", "vitals_risk_score"]:
            assert col in featured.columns

    def test_urgency_encoded_values(self, sample_df):
        cleaned = clean_data(sample_df)
        featured = engineer_features(cleaned)
        assert set(featured["urgency_encoded"].unique()).issubset({0, 1, 2})

    def test_note_word_count_positive(self, sample_df):
        cleaned = clean_data(sample_df)
        featured = engineer_features(cleaned)
        assert (featured["note_word_count"] > 0).all()


class TestEnsemble:
    def test_llm_to_proba_sums_to_one(self):
        for label in ["Low", "Moderate", "High", "Unknown"]:
            proba = llm_to_proba(label)
            assert abs(proba.sum() - 1.0) < 1e-6

    def test_llm_to_proba_high_returns_high_confidence(self):
        proba = llm_to_proba("High")
        assert proba[2] > 0.7  # Index 2 = High class

    def test_llm_to_proba_low_returns_low_confidence(self):
        proba = llm_to_proba("Low")
        assert proba[0] > 0.7  # Index 0 = Low class

    def test_llm_to_proba_unknown_is_uniform(self):
        proba = llm_to_proba("Unknown")
        assert max(proba) - min(proba) < 0.1
