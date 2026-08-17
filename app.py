# ============================================================
# HOSPITAL 30-DAY READMISSION RISK PREDICTION
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import traceback


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Hospital Readmission Prediction",
    page_icon="🏥",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 36px;
        font-weight: 700;
        text-align: center;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        font-size: 17px;
        color: #666666;
        margin-bottom: 30px;
    }

    .risk-box {
        padding: 25px;
        border-radius: 12px;
        text-align: center;
        margin-top: 20px;
    }

    .risk-title {
        font-size: 28px;
        font-weight: 700;
    }

    .probability {
        font-size: 42px;
        font-weight: 700;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "hospital_readmission_model.pkl"
)

PREPROCESSOR_PATH = os.path.join(
    BASE_DIR,
    "models",
    "preprocessor.pkl"
)


# ============================================================
# CHECK MODEL FILES
# ============================================================

if not os.path.exists(MODEL_PATH):

    st.error(
        f"❌ Model file not found:\n{MODEL_PATH}"
    )

    st.stop()


if not os.path.exists(PREPROCESSOR_PATH):

    st.error(
        f"❌ Preprocessor file not found:\n"
        f"{PREPROCESSOR_PATH}"
    )

    st.stop()


# ============================================================
# LOAD MODEL AND PREPROCESSOR
# ============================================================

@st.cache_resource
def load_model():

    model = joblib.load(
        MODEL_PATH
    )

    preprocessor = joblib.load(
        PREPROCESSOR_PATH
    )

    return model, preprocessor


model, preprocessor = load_model()


# ============================================================
# TITLE
# ============================================================

st.markdown(
    """
    <div class="main-title">
        🏥 Hospital 30-Day Readmission Risk Prediction
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
        AI-Assisted Patient Readmission Risk Assessment
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title(
    "Patient Information"
)

st.sidebar.write(
    "Enter the patient's hospital encounter "
    "information to estimate the risk of "
    "30-day readmission."
)


# ============================================================
# GET EXPECTED FEATURES
# ============================================================

if hasattr(
    preprocessor,
    "feature_names_in_"
):

    expected_features = list(
        preprocessor.feature_names_in_
    )

else:

    st.error(
        "The saved preprocessor does not contain "
        "feature_names_in_."
    )

    st.stop()


# ============================================================
# INPUT FORM
# ============================================================

def create_input_form():

    patient_data = {}


    # ========================================================
    # RACE
    # ========================================================

    if "race" in expected_features:

        patient_data["race"] = (
            st.sidebar.selectbox(
                "Race",
                [
                    "Caucasian",
                    "AfricanAmerican",
                    "Hispanic",
                    "Asian",
                    "Other",
                    "Unknown"
                ]
            )
        )


    # ========================================================
    # GENDER
    # ========================================================

    if "gender" in expected_features:

        patient_data["gender"] = (
            st.sidebar.selectbox(
                "Gender",
                [
                    "Female",
                    "Male"
                ]
            )
        )


    # ========================================================
    # AGE
    # ========================================================

    if "age" in expected_features:

        patient_data["age"] = (
            st.sidebar.selectbox(
                "Age Group",
                [
                    "[0-10)",
                    "[10-20)",
                    "[20-30)",
                    "[30-40)",
                    "[40-50)",
                    "[50-60)",
                    "[60-70)",
                    "[70-80)",
                    "[80-90)",
                    "[90-100)"
                ]
            )
        )


    # ========================================================
    # AGE MIDPOINT
    # ========================================================

    if "age_midpoint" in expected_features:

        patient_data["age_midpoint"] = (
            st.sidebar.number_input(
                "Age",
                min_value=0.0,
                max_value=100.0,
                value=65.0,
                step=1.0
            )
        )


    # ========================================================
    # ADMISSION TYPE
    # IMPORTANT:
    # Training data stored this as object/string
    # ========================================================

    if "admission_type_id" in expected_features:

        patient_data["admission_type_id"] = (
            st.sidebar.selectbox(
                "Admission Type",
                [
                    "1",
                    "2",
                    "3",
                    "4",
                    "5",
                    "6",
                    "7",
                    "8"
                ]
            )
        )


    # ========================================================
    # DISCHARGE DISPOSITION
    # IMPORTANT:
    # Training data stored this as object/string
    # ========================================================

    if "discharge_disposition_id" in expected_features:

        patient_data["discharge_disposition_id"] = (
            st.sidebar.selectbox(
                "Discharge Disposition",
                [
                    "1",
                    "2",
                    "3",
                    "4",
                    "5",
                    "6",
                    "7",
                    "8",
                    "9",
                    "10",
                    "11",
                    "12",
                    "13",
                    "14",
                    "15",
                    "16",
                    "17",
                    "18",
                    "19",
                    "20",
                    "22",
                    "23",
                    "24",
                    "25",
                    "27",
                    "28"
                ]
            )
        )


    # ========================================================
    # ADMISSION SOURCE
    # IMPORTANT:
    # Training data stored this as object/string
    # ========================================================

    if "admission_source_id" in expected_features:

        patient_data["admission_source_id"] = (
            st.sidebar.selectbox(
                "Admission Source",
                [
                    "1",
                    "2",
                    "3",
                    "4",
                    "5",
                    "6",
                    "7",
                    "8",
                    "9",
                    "10",
                    "11",
                    "13",
                    "14",
                    "17",
                    "20",
                    "22",
                    "25"
                ]
            )
        )


    # ========================================================
    # NUMERICAL VARIABLES
    # ========================================================

    numerical_defaults = {

        "time_in_hospital": 4,

        "num_lab_procedures": 40,

        "num_procedures": 1,

        "num_medications": 10,

        "number_outpatient": 0,

        "number_emergency": 0,

        "number_inpatient": 0,

        "number_diagnoses": 5,

        "num_medications_active": 5,

        "num_medication_changes": 0,

        "num_medications_steady": 5
    }


    numerical_ranges = {

        "time_in_hospital":
            (1, 20),

        "num_lab_procedures":
            (0, 200),

        "num_procedures":
            (0, 10),

        "num_medications":
            (0, 100),

        "number_outpatient":
            (0, 100),

        "number_emergency":
            (0, 100),

        "number_inpatient":
            (0, 100),

        "number_diagnoses":
            (1, 20),

        "num_medications_active":
            (0, 100),

        "num_medication_changes":
            (0, 30),

        "num_medications_steady":
            (0, 100)
    }


    for feature in expected_features:

        if feature in numerical_defaults:

            minimum, maximum = (
                numerical_ranges[feature]
            )

            patient_data[feature] = (
                st.sidebar.number_input(
                    feature.replace(
                        "_",
                        " "
                    ).title(),

                    min_value=minimum,

                    max_value=maximum,

                    value=numerical_defaults[
                        feature
                    ],

                    step=1
                )
            )


    # ========================================================
    # INSULIN
    # ========================================================

    if "insulin" in expected_features:

        patient_data["insulin"] = (
            st.sidebar.selectbox(
                "Insulin",
                [
                    "No",
                    "Steady",
                    "Up",
                    "Down"
                ]
            )
        )


    # ========================================================
    # MEDICATION CHANGE
    # ========================================================

    if "change" in expected_features:

        patient_data["change"] = (
            st.sidebar.selectbox(
                "Medication Change",
                [
                    "No",
                    "Ch"
                ]
            )
        )


    # ========================================================
    # DIABETES MEDICATION
    # ========================================================

    if "diabetesMed" in expected_features:

        patient_data["diabetesMed"] = (
            st.sidebar.selectbox(
                "Diabetes Medication",
                [
                    "Yes",
                    "No"
                ]
            )
        )


    # ========================================================
    # DIAGNOSIS CATEGORIES
    # ========================================================

    diagnosis_categories = [

        "Circulatory",

        "Diabetes",

        "Respiratory",

        "Digestive",

        "Genitourinary",

        "Skin",

        "Blood",

        "Mental",

        "Neoplasm",

        "Injury",

        "Musculoskeletal",

        "Nervous System",

        "Pregnancy",

        "Congenital",

        "Supplementary",

        "Other",

        "Unknown"
    ]


    for feature in [

        "diag_1_category",

        "diag_2_category",

        "diag_3_category"

    ]:

        if feature in expected_features:

            patient_data[feature] = (
                st.sidebar.selectbox(
                    feature.replace(
                        "_",
                        " "
                    ).title(),

                    diagnosis_categories
                )
            )


    return patient_data


# ============================================================
# CREATE FORM
# ============================================================

patient_data = create_input_form()


# ============================================================
# MAIN DASHBOARD
# ============================================================

st.subheader(
    "📋 Patient Assessment"
)


col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "Model",
        "Logistic Regression"
    )


with col2:

    st.metric(
        "ROC-AUC",
        "0.6786"
    )


with col3:

    st.metric(
        "Recall",
        "56.89%"
    )


st.divider()


# ============================================================
# PREDICTION BUTTON
# ============================================================

predict_button = st.button(
    "🔍 Predict Readmission Risk",
    use_container_width=True
)


# ============================================================
# PREDICTION
# ============================================================

if predict_button:

    # --------------------------------------------------------
    # CREATE DATAFRAME
    # --------------------------------------------------------

    input_df = pd.DataFrame(
        [patient_data]
    )


    # --------------------------------------------------------
    # CHECK REQUIRED FEATURES
    # --------------------------------------------------------

    missing_features = [

        feature

        for feature in expected_features

        if feature not in input_df.columns
    ]


    if missing_features:

        st.error(
            "The dashboard is missing required "
            "model features:"
        )

        st.write(
            missing_features
        )

        st.stop()


    # --------------------------------------------------------
    # KEEP EXACT FEATURE ORDER
    # --------------------------------------------------------

    input_df = input_df[
        expected_features
    ]


    # --------------------------------------------------------
    # FORCE CORRECT DATA TYPES
    # --------------------------------------------------------

    categorical_features = [

        "race",

        "gender",

        "admission_type_id",

        "discharge_disposition_id",

        "admission_source_id",

        "insulin",

        "change",

        "diabetesMed",

        "diag_1_category",

        "diag_2_category",

        "diag_3_category"
    ]


    numerical_features = [

        "age_midpoint",

        "time_in_hospital",

        "num_lab_procedures",

        "num_procedures",

        "num_medications",

        "number_outpatient",

        "number_emergency",

        "number_inpatient",

        "number_diagnoses",

        "num_medications_active",

        "num_medication_changes",

        "num_medications_steady"
    ]


    # Convert categorical values to strings

    for feature in categorical_features:

        if feature in input_df.columns:

            input_df[feature] = (
                input_df[feature]
                .astype(str)
            )


    # Convert numerical values to float

    for feature in numerical_features:

        if feature in input_df.columns:

            input_df[feature] = pd.to_numeric(
                input_df[feature],
                errors="coerce"
            )


    # --------------------------------------------------------
    # CHECK INPUT FOR MISSING VALUES
    # --------------------------------------------------------

    if input_df.isnull().any().any():

        st.error(
            "Some patient inputs are missing or "
            "invalid."
        )

        st.dataframe(
            input_df
        )

        st.stop()


    # --------------------------------------------------------
    # DEBUG INFORMATION
    # --------------------------------------------------------

    with st.expander(
        "🔎 View Model Input"
    ):

        st.dataframe(
            input_df.T.rename(
                columns={
                    0: "Value"
                }
            )
        )

        st.write(
            "Input data types:"
        )

        st.write(
            input_df.dtypes.astype(str)
        )


    # ========================================================
    # PREPROCESSING
    # ========================================================

    try:

        processed_input = (
            preprocessor.transform(
                input_df
            )
        )

    except Exception as e:

        st.error(
            "❌ Preprocessing failed."
        )

        st.code(
            traceback.format_exc()
        )

        st.stop()


    # --------------------------------------------------------
    # CONVERT SPARSE MATRIX
    # --------------------------------------------------------

    if hasattr(
        processed_input,
        "toarray"
    ):

        processed_input = (
            processed_input.toarray()
        )


    # --------------------------------------------------------
    # CONVERT TO NUMERIC NUMPY ARRAY
    # --------------------------------------------------------

    try:

        processed_input = np.asarray(
            processed_input,
            dtype=np.float64
        )

    except Exception:

        st.error(
            "❌ The preprocessor produced "
            "non-numeric values."
        )

        st.code(
            traceback.format_exc()
        )

        st.stop()


    # --------------------------------------------------------
    # CHECK SHAPE
    # --------------------------------------------------------

    if processed_input.ndim == 1:

        processed_input = (
            processed_input.reshape(
                1,
                -1
            )
        )


    # --------------------------------------------------------
    # CHECK FOR NaN / INFINITY
    # --------------------------------------------------------

    if not np.isfinite(
        processed_input
    ).all():

        st.error(
            "❌ The preprocessor produced "
            "NaN or infinite values."
        )

        st.write(
            "Processed input:"
        )

        st.write(
            processed_input
        )

        st.stop()


    # ========================================================
    # MODEL PREDICTION
    # ========================================================

    try:

        probability = float(
            model.predict_proba(
                processed_input
            )[0][1]
        )

        prediction = int(
            probability >= 0.50
        )

    except Exception:

        st.error(
            "❌ Model prediction failed."
        )

        st.code(
            traceback.format_exc()
        )

        st.stop()


    # ========================================================
    # RESULT
    # ========================================================

    st.subheader(
        "🎯 Prediction Result"
    )


    result_col1, result_col2 = (
        st.columns(2)
    )


    with result_col1:

        st.metric(
            "30-Day Readmission Probability",
            f"{probability * 100:.2f}%"
        )


    with result_col2:

        st.metric(
            "Risk Classification",

            (
                "HIGH RISK"
                if prediction == 1
                else "LOW RISK"
            )
        )


    # ========================================================
    # PROGRESS BAR
    # ========================================================

    st.write(
        "Predicted Readmission Probability"
    )

    st.progress(
        min(
            max(
                probability,
                0.0
            ),
            1.0
        )
    )


    # ========================================================
    # RESULT MESSAGE
    # ========================================================

    if prediction == 1:

        st.error(
            "⚠️ HIGH RISK: The model predicts "
            "that this patient has a probability "
            "of 50% or higher of 30-day readmission."
        )

    else:

        st.success(
            "✅ LOW RISK: The model predicts "
            "that this patient's probability "
            "of 30-day readmission is below 50%."
        )


    # ========================================================
    # PREDICTED CLASS
    # ========================================================

    st.write(
        f"**Predicted Class:** {prediction}"
    )

    if prediction == 1:

        st.write(
            "1 = 30-Day Readmission"
        )

    else:

        st.write(
            "0 = No 30-Day Readmission"
        )


    # ========================================================
    # PATIENT INFORMATION
    # ========================================================

    with st.expander(
        "View Patient Information"
    ):

        st.dataframe(
            input_df.T.rename(
                columns={
                    0: "Value"
                }
            )
        )


# ============================================================
# MODEL INFORMATION
# ============================================================

st.divider()


with st.expander(
    "📊 Model Information"
):

    st.write(
        "**Model:** Logistic Regression"
    )

    st.write(
        "**Target:** 30-Day Hospital Readmission"
    )

    st.write(
        "**Decision Threshold:** 0.50"
    )

    st.write(
        "**Accuracy:** 80.38%"
    )

    st.write(
        "**Precision:** 18.61%"
    )

    st.write(
        "**Recall:** 57.02%"
    )

    st.write(
        "**F1-Score:** 28.06%"
    )

    st.write(
        "**ROC-AUC:** 0.6783"
    )


# ============================================================
# DISCLAIMER
# ============================================================

st.divider()


st.caption(
    "⚠️ This system is an academic machine learning "
    "prototype for hospital readmission risk assessment. "
    "It does not provide a medical diagnosis and should "
    "not replace professional clinical judgment."
)