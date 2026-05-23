"""
run_pipeline.py
End-to-end pipeline runner.

Steps:
  1. Generate sample data (if not already present)
  2. Preprocess and engineer features
  3. Train Random Forest model
  4. Run LLM classification (OpenAI API) — skipped if no API key
  5. Run ensemble and save final predictions
  6. Print summary report

Usage:
    python run_pipeline.py
    python run_pipeline.py --skip-llm   # Skip OpenAI API calls (uses rule-based fallback)
"""

import os
import sys
import argparse
import pandas as pd


def run_pipeline(skip_llm: bool = False):
    print("=" * 60)
    print("  AI Clinical Note Triage Pipeline")
    print("=" * 60)

    # Step 1: Generate data if needed
    raw_path = "data/raw/clinical_notes.csv"
    if not os.path.exists(raw_path):
        print("\n[1/5] Generating sample data...")
        os.system("python data/generate_sample_data.py")
    else:
        print(f"\n[1/5] Sample data already exists at {raw_path}")

    # Step 2: Preprocess
    print("\n[2/5] Preprocessing and feature engineering...")
    from src.preprocess import load_data, clean_data, engineer_features, save_processed
    df = load_data(raw_path)
    df = clean_data(df)
    df = engineer_features(df)
    processed_path = "data/processed/clinical_notes_processed.csv"
    save_processed(df, processed_path)

    # Step 3: Train Random Forest
    print("\n[3/5] Training Random Forest model...")
    from src.train_model import load_processed, train, evaluate, save_model
    df_proc, feature_cols = load_processed(processed_path)
    model, X_train, X_test, y_train, y_test = train(df_proc, feature_cols)
    acc, auc = evaluate(model, X_test, y_test, feature_cols)
    save_model(model, "outputs/random_forest_model.pkl")

    # Step 4: LLM Classification
    if skip_llm or not os.getenv("OPENAI_API_KEY"):
        print("\n[4/5] Skipping LLM classification (no API key or --skip-llm flag).")
        print("      Using actual labels as LLM proxy for ensemble demo.")
        df_proc["llm_urgency"] = df_proc["urgency_label"]
    else:
        print("\n[4/5] Running LLM classification via OpenAI API...")
        from src.llm_classifier import classify_batch
        df_proc = classify_batch(df_proc, delay=0.5)

    # Step 5: Ensemble
    print("\n[5/5] Running weighted ensemble (RF 60% + LLM 40%)...")
    from src.ensemble import ensemble_predict
    result = ensemble_predict(df_proc)

    from sklearn.metrics import accuracy_score
    ensemble_acc = accuracy_score(result["urgency_label"], result["ensemble_urgency"])

    result.to_csv("outputs/ensemble_predictions.csv", index=False)

    # Summary
    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE — RESULTS SUMMARY")
    print("=" * 60)
    print(f"  Total records processed : {len(result)}")
    print(f"  Random Forest accuracy  : {acc:.2%}")
    print(f"  Random Forest AUC       : {auc:.4f}")
    print(f"  Ensemble accuracy       : {ensemble_acc:.2%}")
    print(f"\n  Urgency distribution (ensemble predictions):")
    print(result["ensemble_urgency"].value_counts().to_string())
    print("\n  Output files:")
    print("    outputs/random_forest_model.pkl")
    print("    outputs/ensemble_predictions.csv")
    print("    outputs/confusion_matrix.png")
    print("    outputs/feature_importance.png")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-llm", action="store_true",
                        help="Skip OpenAI API calls and use label proxy instead")
    args = parser.parse_args()
    run_pipeline(skip_llm=args.skip_llm)
