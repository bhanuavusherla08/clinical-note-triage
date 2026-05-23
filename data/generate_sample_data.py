"""
Generates a realistic synthetic clinical notes dataset.
Run this once to create data/raw/clinical_notes.csv
"""

import pandas as pd
import numpy as np
import random
import os

random.seed(42)
np.random.seed(42)

DEPARTMENTS = ["Emergency", "Cardiology", "General Medicine", "Oncology", "Neurology", "Orthopedics"]
VISIT_TYPES = ["Inpatient", "Outpatient", "Emergency", "Follow-up"]
URGENCY_LABELS = ["Low", "Moderate", "High"]

LOW_NOTES = [
    "Patient presents for routine follow-up. No new complaints. Vitals stable. Continue current medications.",
    "Annual wellness visit. Patient reports feeling well. No acute issues. Labs ordered for routine screening.",
    "Patient here for medication refill. Blood pressure well controlled. No side effects reported.",
    "Follow-up for mild hypertension. Patient compliant with lifestyle changes. BP 128/82. No changes needed.",
    "Routine post-operative check at 6 weeks. Wound healed well. Patient ambulating normally. No concerns.",
    "Patient seen for mild upper respiratory infection. Symptoms improving. Advised rest and fluids.",
    "Diabetes management visit. HbA1c 6.8, improved from last visit. Continue metformin. Diet counseling given.",
    "Patient presents with mild lower back pain for 2 weeks. No radiculopathy. Prescribed NSAIDs and PT referral.",
]

MODERATE_NOTES = [
    "Patient presents with chest tightness and mild shortness of breath. EKG shows no acute changes. Troponin pending. Monitoring overnight.",
    "67-year-old with worsening dyspnea over 3 days. O2 sat 94% on room air. CXR shows mild pulmonary edema. Starting diuretics.",
    "Patient with known COPD presenting with increased cough and yellow sputum. Mild wheezing on exam. Starting azithromycin and prednisone burst.",
    "Post-surgical patient with fever of 38.6. Wound site shows mild erythema. Blood cultures drawn. Broad spectrum antibiotics started.",
    "Type 2 diabetic with blood glucose of 380. No ketones. Altered compliance with medications. Insulin adjustment and dietary review.",
    "Patient with cellulitis of left lower extremity. Moderate erythema and warmth. Started on IV antibiotics. Monitoring for progression.",
    "Elderly patient with new onset confusion. Urinalysis positive for infection. Starting antibiotics. Family at bedside.",
]

HIGH_NOTES = [
    "Patient brought in unresponsive. GCS 6. Pupils unequal. CT head ordered emergently. Neurosurgery notified stat.",
    "STEMI confirmed on EKG. Cath lab activated. Patient taken immediately for primary PCI. Aspirin and heparin given.",
    "Massive GI bleed. BP 80/50. HR 128. Two large bore IVs placed. Type and cross. GI on call notified. ICU transfer.",
    "Septic shock. Temp 39.8, HR 135, BP 78/45. Lactic acid 4.2. Starting broad spectrum antibiotics and aggressive IV fluids. ICU admission.",
    "Patient with known PE presenting with severe dyspnea and hypoxia. O2 sat 82% on 15L NRB. TPA being considered. Pulm critical care stat.",
    "Acute stroke symptoms. Last known well 45 minutes ago. NIHSS 16. CT perfusion ordered. Stroke team activated. tPA window open.",
    "Anaphylaxis post bee sting. Throat swelling, BP dropping. Epinephrine given IM. Airway management being prepared.",
]

def generate_vitals(urgency):
    if urgency == "Low":
        hr = random.randint(60, 90)
        bp_sys = random.randint(110, 135)
        bp_dia = random.randint(70, 88)
        temp = round(random.uniform(36.4, 37.2), 1)
        o2 = random.randint(97, 100)
    elif urgency == "Moderate":
        hr = random.randint(88, 115)
        bp_sys = random.randint(90, 165)
        bp_dia = random.randint(55, 100)
        temp = round(random.uniform(37.2, 39.0), 1)
        o2 = random.randint(92, 97)
    else:
        hr = random.randint(110, 145)
        bp_sys = random.randint(70, 100)
        bp_dia = random.randint(40, 65)
        temp = round(random.uniform(38.5, 40.2), 1)
        o2 = random.randint(80, 92)
    return hr, bp_sys, bp_dia, temp, o2

rows = []
for i in range(500):
    urgency = random.choices(URGENCY_LABELS, weights=[0.5, 0.3, 0.2])[0]
    dept = random.choice(DEPARTMENTS)
    visit = random.choice(VISIT_TYPES)
    age = random.randint(18, 92)
    prior_visits = random.randint(0, 12) if urgency != "High" else random.randint(2, 15)
    diagnosis_codes = random.randint(1, 4) if urgency == "Low" else random.randint(2, 8)
    hr, bp_sys, bp_dia, temp, o2 = generate_vitals(urgency)

    if urgency == "Low":
        note = random.choice(LOW_NOTES)
    elif urgency == "Moderate":
        note = random.choice(MODERATE_NOTES)
    else:
        note = random.choice(HIGH_NOTES)

    rows.append({
        "patient_id": f"PT{str(i+1001).zfill(5)}",
        "age": age,
        "department": dept,
        "visit_type": visit,
        "prior_visits_12mo": prior_visits,
        "num_diagnosis_codes": diagnosis_codes,
        "heart_rate": hr,
        "bp_systolic": bp_sys,
        "bp_diastolic": bp_dia,
        "temperature": temp,
        "o2_saturation": o2,
        "clinical_note": note,
        "urgency_label": urgency,
    })

df = pd.DataFrame(rows)
os.makedirs("data/raw", exist_ok=True)
df.to_csv("data/raw/clinical_notes.csv", index=False)
print(f"Generated {len(df)} records -> data/raw/clinical_notes.csv")
print(df["urgency_label"].value_counts())
