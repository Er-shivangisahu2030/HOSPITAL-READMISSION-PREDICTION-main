# Hospital Readmission Prediction

A machine learning project that predicts whether a diabetic patient is likely
to be **readmitted to the hospital within 30 days** of discharge, based on
their hospital encounter data.

The final model is a **Logistic Regression** classifier, deployed through an
interactive **Streamlit** app for patient-level risk assessment.

---

## Problem Statement

Hospital readmissions within 30 days of discharge are a costly and important
healthcare problem — they increase costs, use up hospital resources, and can
signal gaps in post-discharge care. Hospitals collect a lot of patient and
encounter-level data, but it's hard to spot at-risk patients manually.

This project builds a machine learning pipeline that takes historical hospital
encounter data and predicts the likelihood that a given patient will be
readmitted within 30 days.

---

## Dataset

The raw dataset is `data/raw/diabetic_data.csv` — the "Diabetes 130-US
hospitals" dataset, containing about 101,766 hospital encounters for diabetic
patients across 50 columns (demographics, admission details, lab/procedure
counts, diagnoses, medications, and the outcome column `readmitted`).

`readmitted` originally has 3 possible values: `NO`, `>30`, `<30`. This
project only cares about early readmission, so it's converted into a binary
target column, `readmission_30`:

- `1` -> patient was readmitted within 30 days
- `0` -> patient was not readmitted within 30 days, or was readmitted after 30+ days

Only about **11%** of patients fall into the positive (readmitted) class, so
the dataset is fairly imbalanced.

---

## Technologies Used

- Python, Pandas, NumPy
- Scikit-learn (preprocessing pipelines, Logistic Regression, metrics)
- Streamlit (interactive web app)
- Jupyter Notebooks (exploration)

---

## Project Workflow

```text
Raw Data (diabetic_data.csv)
        |
        v
Data Cleaning        (drop unusable columns, handle missing values)
        |
        v
Feature Engineering  (age midpoint, diagnosis categories, medication summaries)
        |
        v
Target Creation      (readmission_30, from the original readmitted column)
        |
        v
Train / Test Split   (80 / 20, stratified)
        |
        v
Preprocessing         (imputing, scaling, one-hot encoding - fit on train only)
        |
        v
Logistic Regression   (class_weight="balanced")
        |
        v
Evaluation             (accuracy, precision, recall, F1, ROC-AUC)
        |
        v
Saved Model + Preprocessor  (models/*.pkl)
        |
        v
Streamlit App          (app.py)
```

---

## Folder Structure

```text
HOSPITAL-READMISSION-PREDICTION-main/
|
├── app.py                       # Streamlit app for patient-level predictions
├── data/
│   ├── raw/
│   │   └── diabetic_data.csv     # Original dataset
│   └── processed/
│       ├── X_train.npy
│       ├── X_test.npy
│       ├── y_train.npy
│       └── y_test.npy            # Already-preprocessed train/test arrays
│
├── models/
│   ├── hospital_readmission_model.pkl   # Trained Logistic Regression model
│   └── preprocessor.pkl                 # Fitted preprocessing pipeline
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_preprocessing.ipynb
│   └── 03_model_training.ipynb
│
├── src/
│   ├── preprocessing.py         # Cleaning + feature engineering functions
│   ├── train.py                 # Trains and saves the model
│   └── predict.py               # Loads the model and makes predictions
│
├── readme.md
└── requieremts .txt              # Python dependencies
```

---

## How to Run

1. Install dependencies:

   ```bash
   pip install -r "requieremts .txt"
   ```

2. Train the model from scratch (reads the raw CSV, saves the model and
   preprocessor to `models/`):

   ```bash
   python src/train.py
   ```

3. Launch the Streamlit app:

   ```bash
   streamlit run app.py
   ```

The notebooks in `notebooks/` walk through the same process step by step, in
the order: data understanding -> preprocessing -> model training.

---

## Model Used

**Logistic Regression** with `class_weight="balanced"` was chosen as the
final model. Simpler tree-based models (Random Forest, Gradient Boosting)
were also tried during exploration (see `notebooks/03_model_training.ipynb`),
but with default settings they mostly predicted "not readmitted" for almost
everyone -- high accuracy, but very low recall, which defeats the purpose of
the model. Logistic Regression with balanced class weights gave a much more
useful trade-off between catching at-risk patients (recall) and not raising
too many false alarms (precision).

---

## Evaluation Metrics

Since only about 11% of patients are readmitted within 30 days, **accuracy
alone is misleading** -- a model that always predicts "not readmitted" would
already score around 89% accuracy while being completely useless. Because of
that, **recall and F1-score** matter more here: missing a patient who is
actually going to be readmitted (a false negative) is more costly than a
false alarm, since it means a real at-risk patient doesn't get extra
attention before discharge.

### Results (measured by running `src/train.py` on the current pipeline)

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 0.671  |
| Precision | 0.186  |
| Recall    | 0.575  |
| F1-Score  | 0.280  |
| ROC-AUC   | 0.679  |

A few simple, explainable alternatives were tried to see if the F1-score
could be improved without adding complexity:

- Different `C` (regularization strength) values for Logistic Regression --
  no meaningful change.
- A Random Forest -- a very slightly higher F1-score, but noticeably **lower
  recall**, meaning it misses more at-risk patients. Since recall matters
  more for this problem, this wasn't considered a real improvement.

Because none of these gave a genuine improvement, the original, simpler
Logistic Regression was kept.

---

## Limitations

- The model's precision is low -- most patients flagged as "high risk" are
  not actually readmitted within 30 days. It's better suited as a first-pass
  screening tool than a final decision-maker.
- The dataset only covers diabetic patients across a limited set of US
  hospitals from 1999-2008, so it may not generalize to other patient
  populations or more recent clinical practices.
- Diagnosis codes are grouped into broad categories, which loses some
  clinical detail that a more specialized encoding might keep.

## Future Improvements

- Try more thorough hyperparameter tuning or resampling techniques (e.g.
  SMOTE) to improve recall further.
- Add model explainability (e.g. SHAP values) so clinicians can see *why* a
  patient was flagged as high risk.
- Retrain on more recent hospital data if it becomes available.
