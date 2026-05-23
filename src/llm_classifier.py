"""
src/llm_classifier.py
Uses the OpenAI API to classify clinical note urgency.
Returns Low / Moderate / High for each note.
Set your OPENAI_API_KEY in a .env file or as an environment variable.
"""

import os
import time
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM_PROMPT = """You are a clinical triage assistant. 
Your job is to read a clinical note and classify patient urgency as exactly one of:
- Low: Routine, stable, no immediate risk
- Moderate: Needs attention within hours, some risk indicators present
- High: Immediate intervention required, life-threatening signs

Respond with ONLY one word: Low, Moderate, or High. No explanation."""


def classify_note(note: str, retries: int = 3) -> str:
    """
    Sends a single clinical note to GPT and returns urgency label.
    Retries up to 3 times on API errors.
    """
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Clinical Note:\n{note}"}
                ],
                max_tokens=5,
                temperature=0,
            )
            label = response.choices[0].message.content.strip()
            if label in ["Low", "Moderate", "High"]:
                return label
            return "Unknown"
        except Exception as e:
            print(f"API error on attempt {attempt + 1}: {e}")
            time.sleep(2 ** attempt)
    return "Unknown"


def classify_batch(df: pd.DataFrame, note_col: str = "clinical_note", delay: float = 0.3) -> pd.DataFrame:
    """
    Classifies all notes in a dataframe.
    Adds an 'llm_urgency' column.
    delay: seconds between API calls to avoid rate limiting.
    """
    print(f"Classifying {len(df)} notes via OpenAI API...")
    labels = []
    for i, note in enumerate(df[note_col]):
        label = classify_note(note)
        labels.append(label)
        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{len(df)}")
        time.sleep(delay)
    df = df.copy()
    df["llm_urgency"] = labels
    print("LLM classification complete.")
    return df


def llm_label_to_numeric(label: str) -> int:
    mapping = {"Low": 0, "Moderate": 1, "High": 2, "Unknown": -1}
    return mapping.get(label, -1)


if __name__ == "__main__":
    df = pd.read_csv("data/raw/clinical_notes.csv")
    # Run on a small sample to test
    sample = df.head(10).copy()
    sample = classify_batch(sample)
    print(sample[["patient_id", "urgency_label", "llm_urgency"]])
    print("\nAccuracy on sample:",
          (sample["urgency_label"] == sample["llm_urgency"]).mean().round(2))
