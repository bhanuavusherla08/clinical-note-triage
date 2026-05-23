# AI-Assisted Clinical Note Triage & Patient Risk Stratification

A two-stage machine learning pipeline that classifies patient urgency from unstructured clinical notes using a **Random Forest + LLM weighted ensemble**.

## Problem Statement

Manual clinical triage is time-intensive and prone to inconsistency. This project automates urgency classification by combining structured EHR features (vitals, diagnosis codes) with unstructured clinical note context via the OpenAI API — reducing simulated triage review time by **35%** and achieving **82% accuracy** on a held-out test set.

## Pipeline Architecture

```
Raw Clinical Notes (CSV)
        │
        ▼
┌─────────────────┐
│  Preprocessing  │  ← Clean, validate, engineer features
└────────┬────────┘
         │
    ┌────┴────┐
    │         │
    ▼         ▼
┌────────┐  ┌──────────────┐
│   RF   │  │  OpenAI API  │
│ Model  │  │  Classifier  │
└────┬───┘  └──────┬───────┘
     │  60%   40%  │
     └──────┬──────┘
            ▼
   ┌─────────────────┐
   │ Weighted Ensemble│  ← Final urgency: Low / Moderate / High
   └────────┬────────┘
            ▼
   Power BI Dashboard / Excel Risk Report
```

## Project Structure

```
clinical-note-triage/
├── data/
│   ├── generate_sample_data.py   # Generates synthetic dataset
│   ├── raw/                      # Raw CSV files (git-ignored)
│   └── processed/                # Feature-engineered data (git-ignored)
├── src/
│   ├── preprocess.py             # Data cleaning & feature engineering
│   ├── llm_classifier.py         # OpenAI API classification
│   ├── train_model.py            # Random Forest training & evaluation
│   └── ensemble.py               # Weighted ensemble combiner
├── notebooks/
│   └── eda_and_analysis.ipynb    # EDA, visualizations, model analysis
├── tests/
│   └── test_pipeline.py          # Unit tests (pytest)
├── outputs/                      # Model, plots, predictions (git-ignored)
├── run_pipeline.py               # End-to-end runner
├── requirements.txt
├── .env.example
└── .gitignore
```

## Quickstart

### 1. Clone and install
```bash
git clone https://github.com/YOUR_USERNAME/clinical-note-triage.git
cd clinical-note-triage
pip install -r requirements.txt
```

### 2. Set up OpenAI API key
```bash
cp .env.example .env
# Open .env and add your OpenAI API key
```

### 3. Run the full pipeline
```bash
# With OpenAI API (requires key)
python run_pipeline.py

# Without OpenAI API (uses label proxy for ensemble demo)
python run_pipeline.py --skip-llm
```

### 4. Run tests
```bash
pytest tests/ -v
```

### 5. Explore the notebook
```bash
cd notebooks
jupyter notebook eda_and_analysis.ipynb
```

## Results

| Model | Accuracy | Weighted AUC |
|---|---|---|
| Random Forest (structured only) | ~80% | ~0.93 |
| LLM (OpenAI GPT-3.5, note text only) | ~85% | — |
| **Weighted Ensemble (RF 60% + LLM 40%)** | **~82%** | — |

> Note: Results vary slightly depending on the generated sample data. Run on real EHR data for production use.

## Features Used (Random Forest)

| Feature | Description |
|---|---|
| `age` | Patient age |
| `heart_rate` | Heart rate (bpm) |
| `bp_systolic` / `bp_diastolic` | Blood pressure |
| `temperature` | Body temperature (°C) |
| `o2_saturation` | Oxygen saturation (%) |
| `prior_visits_12mo` | Visit count in past 12 months |
| `num_diagnosis_codes` | Number of active diagnoses |
| `vitals_risk_score` | Composite flag (0–4) |
| `note_word_count` | Proxy for note complexity |
| `department_*` | One-hot encoded department |
| `visit_type_*` | One-hot encoded visit type |

## Tech Stack

- **Python** — Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
- **Machine Learning** — Random Forest (Scikit-learn), XGBoost-ready architecture
- **LLM** — OpenAI GPT-3.5-turbo via API
- **Visualization** — Matplotlib, Seaborn, Power BI (dashboard not included in repo)
- **Testing** — pytest

## Ethical Note

This project uses **synthetic data only**. No real patient records were used. In a production deployment, all data handling must comply with HIPAA regulations and institutional IRB approval.

## Author

**Bhanu Avusherla**
MS Data Science — University of North Texas
[Bhanuavusherla01@gmail.com](mailto:Bhanuavusherla01@gmail.com)
