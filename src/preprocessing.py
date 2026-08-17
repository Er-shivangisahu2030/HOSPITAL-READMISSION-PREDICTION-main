# ============================================================
# HOSPITAL READMISSION - PREPROCESSING
#
# This file takes the raw diabetic_data.csv file and turns it
# into a clean dataframe that is ready to be split into
# features (X) and target (y) in train.py.
# ============================================================

import pandas as pd
import numpy as np


# ============================================================
# LOAD DATA
# ============================================================

def load_data(file_path):
    """Load the raw hospital readmission dataset."""
    df = pd.read_csv(file_path)
    return df


# ============================================================
# BASIC CLEANING
# ============================================================

def clean_data(df):
    """Replace '?' with NaN and drop columns that are not useful for modeling."""
    df = df.copy()

    # The dataset uses '?' instead of an actual missing value marker
    df = df.replace("?", np.nan)

    # encounter_id / patient_nbr are identifiers, not predictive features.
    # weight, max_glu_serum, A1Cresult, medical_specialty and payer_code are
    # mostly missing. examide and citoglipton only have one possible value.
    columns_to_drop = [
        "encounter_id", "patient_nbr", "weight", "max_glu_serum",
        "A1Cresult", "medical_specialty", "payer_code",
        "examide", "citoglipton",
    ]
    df = df.drop(columns=columns_to_drop, errors="ignore")

    return df


# ============================================================
# HANDLE MISSING VALUES
# ============================================================

def handle_missing_values(df):
    """Fill missing categorical values with 'Unknown' instead of dropping rows."""
    df = df.copy()

    columns_with_missing_values = ["race", "diag_1", "diag_2", "diag_3"]

    for column in columns_with_missing_values:
        if column in df.columns:
            df[column] = df[column].fillna("Unknown")

    return df


# ============================================================
# CONVERT AGE
# ============================================================

def convert_age(df):
    """Turn age ranges like '[70-80)' into a single numeric midpoint (75)."""
    df = df.copy()

    if "age" in df.columns:
        age_bounds = df["age"].str.extract(r"(\d+)-(\d+)").astype(float)
        df["age_midpoint"] = (age_bounds[0] + age_bounds[1]) / 2
        df = df.drop(columns=["age"])

    return df


# ============================================================
# CONVERT ADMISSION VARIABLES
# ============================================================

def convert_admission_variables(df):
    """
    admission_type_id, discharge_disposition_id and admission_source_id are
    numeric codes, but they represent categories, not real quantities.
    Converting them to strings makes sure they get one-hot encoded later
    instead of being treated as numbers.
    """
    df = df.copy()

    id_columns = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]

    for column in id_columns:
        if column in df.columns:
            df[column] = df[column].astype(str)

    return df


# ============================================================
# DIAGNOSIS CATEGORY
# ============================================================

def categorize_diagnosis(code):
    """Map an ICD-9 diagnosis code to a broad diagnosis category."""
    if pd.isna(code):
        return "Unknown"

    try:
        code_num = float(code)
    except ValueError:
        # A handful of codes start with a letter (e.g. "V27") and don't fit
        # into the numeric ranges below
        return "Unknown"

    if 390 <= code_num <= 459 or code_num == 785:
        return "Circulatory"
    elif 460 <= code_num <= 519 or code_num == 786:
        return "Respiratory"
    elif 520 <= code_num <= 579 or code_num == 787:
        return "Digestive"
    elif 250 <= code_num < 251:
        return "Diabetes"
    elif 800 <= code_num <= 999:
        return "Injury"
    elif 580 <= code_num <= 629 or code_num == 788:
        return "Genitourinary"
    elif 710 <= code_num <= 739:
        return "Musculoskeletal"
    elif 140 <= code_num <= 239:
        return "Neoplasm"
    elif 680 <= code_num <= 709:
        return "Skin"
    elif 290 <= code_num <= 319:
        return "Mental"
    elif 320 <= code_num <= 389:
        return "Nervous System"
    elif 280 <= code_num <= 289:
        return "Blood"
    elif 630 <= code_num <= 679:
        return "Pregnancy"
    elif 740 <= code_num <= 759:
        return "Congenital"
    elif 760 <= code_num <= 779:
        return "Supplementary"
    else:
        return "Other"


def create_diagnosis_categories(df):
    """
    There are ~700 unique ICD-9 codes across diag_1/diag_2/diag_3, which is
    too many for one-hot encoding to handle well. Grouping them into ~15
    broad categories keeps the useful clinical information while reducing
    the number of resulting columns.
    """
    df = df.copy()

    diagnosis_columns = ["diag_1", "diag_2", "diag_3"]

    for column in diagnosis_columns:
        if column in df.columns:
            df[column + "_category"] = df[column].apply(categorize_diagnosis)

    df = df.drop(columns=diagnosis_columns, errors="ignore")

    return df


# ============================================================
# MEDICATION FEATURES
# ============================================================

def create_medication_features(df):
    """
    The dataset has 20+ individual medication columns (metformin, insulin,
    etc.), each marked as "No", "Steady", "Up" or "Down". Instead of feeding
    all of them into the model separately, summarize them into 3 features:
    how many medications the patient is on, how many changed dose, and
    how many stayed steady.
    """
    df = df.copy()

    medication_columns = [
        "metformin", "repaglinide", "nateglinide", "chlorpropamide",
        "glimepiride", "acetohexamide", "glipizide", "glyburide",
        "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
        "miglitol", "troglitazone", "tolazamide", "insulin",
        "glyburide-metformin", "glipizide-metformin",
        "glimepiride-pioglitazone", "metformin-rosiglitazone",
        "metformin-pioglitazone",
    ]
    medication_columns = [c for c in medication_columns if c in df.columns]

    df["num_medications_active"] = (df[medication_columns] != "No").sum(axis=1)
    df["num_medication_changes"] = df[medication_columns].isin(["Up", "Down"]).sum(axis=1)
    df["num_medications_steady"] = (df[medication_columns] == "Steady").sum(axis=1)

    return df


# ============================================================
# TARGET VARIABLE
# ============================================================

def create_target(df):
    """
    The original 'readmitted' column has 3 values: 'NO', '>30', '<30'.
    We only care about early (within 30 days) readmissions, so turn this
    into a binary target: 1 if the patient was readmitted within 30 days,
    0 otherwise. The original 'readmitted' column is kept in the dataframe
    (train.py drops it from the features so it isn't used as a predictor).
    """
    df = df.copy()

    if "readmitted" in df.columns:
        df["readmission_30"] = (df["readmitted"] == "<30").astype(int)

    return df


# ============================================================
# COMPLETE PREPROCESSING PIPELINE
# ============================================================

def preprocess_data(file_path):
    """Run the full preprocessing pipeline on the raw dataset and return a clean dataframe."""
    df = load_data(file_path)
    df = clean_data(df)
    df = handle_missing_values(df)
    df = convert_age(df)
    df = convert_admission_variables(df)
    df = create_diagnosis_categories(df)
    df = create_medication_features(df)
    df = create_target(df)

    return df
