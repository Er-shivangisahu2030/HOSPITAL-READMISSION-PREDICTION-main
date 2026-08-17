# ============================================================
# HOSPITAL READMISSION - PREDICTION
#
# Loads the trained model + preprocessor and predicts whether a
# patient is likely to be readmitted within 30 days.
# ============================================================

import os
import joblib


# ============================================================
# MODEL PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "hospital_readmission_model.pkl")
PREPROCESSOR_PATH = os.path.join(PROJECT_ROOT, "models", "preprocessor.pkl")


# ============================================================
# LOAD MODEL
# ============================================================

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_readmission(patient_data):
    """
    Predict 30-day hospital readmission risk for a single patient.

    Parameters
    ----------
    patient_data : pandas.DataFrame
        One row of patient information, using the same engineered
        feature columns the model was trained on (see preprocessing.py).

    Returns
    -------
    probability : float
        Predicted probability of 30-day readmission.
    prediction : int
        0 = No readmission, 1 = 30-day readmission.
    risk_level : str
        "LOW" or "HIGH", based on a 0.50 probability threshold.
    """
    processed_data = preprocessor.transform(patient_data)

    probability = model.predict_proba(processed_data)[:, 1][0]

    threshold = 0.50
    prediction = int(probability >= threshold)
    risk_level = "HIGH" if prediction == 1 else "LOW"

    return probability, prediction, risk_level


# ============================================================
# QUICK TEST
# ============================================================

if __name__ == "__main__":
    print("=" * 70)
    print("HOSPITAL READMISSION PREDICTION SYSTEM")
    print("=" * 70)
    print("\nModel and preprocessor loaded successfully.")
    print("predict_readmission() is ready to use.")
