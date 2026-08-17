# ============================================================
# HOSPITAL READMISSION - TRAINING
#
# Loads the raw data, preprocesses it, trains a Logistic
# Regression model to predict 30-day readmission, evaluates it,
# and saves the trained model + preprocessor to models/.
# ============================================================

import os
import sys
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "diabetic_data.csv")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "hospital_readmission_model.pkl")
PREPROCESSOR_PATH = os.path.join(PROJECT_ROOT, "models", "preprocessor.pkl")

# Let this script import preprocessing.py, which sits in the same folder
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import preprocess_data


# ============================================================
# LOAD AND PREPROCESS DATA
# ============================================================

df = preprocess_data(DATA_PATH)

print("=" * 70)
print("DATA LOADED AND PREPROCESSED")
print("=" * 70)
print("Rows:", len(df))
print("Columns:", len(df.columns))


# ============================================================
# FEATURES AND TARGET
#
# readmission_30 is the target. readmitted is the original 3-value
# column it was derived from, so it has to be dropped too or the
# model would just be reading the answer from the features.
# ============================================================

X = df.drop(columns=["readmission_30", "readmitted"], errors="ignore")
y = df["readmission_30"]


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

print("\n" + "=" * 70)
print("TRAIN / TEST SPLIT")
print("=" * 70)
print("Training rows:", len(X_train))
print("Testing rows :", len(X_test))


# ============================================================
# PREPROCESSING PIPELINE
#
# Numerical columns are imputed with the median and scaled.
# Categorical columns are imputed with the most frequent value
# and one-hot encoded. The pipeline is fit on the training data
# only, then used to transform both train and test data, so no
# information from the test set leaks into training.
# ============================================================

categorical_features = X_train.select_dtypes(include=["object"]).columns.tolist()
numerical_features = X_train.select_dtypes(exclude=["object"]).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features),
])

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("\n" + "=" * 70)
print("PREPROCESSING COMPLETE")
print("=" * 70)
print("Training shape:", X_train_processed.shape)
print("Testing shape :", X_test_processed.shape)


# ============================================================
# TRAIN MODEL
#
# Only about 11% of patients are readmitted within 30 days, so
# class_weight="balanced" is used to stop the model from just
# predicting "no readmission" for everyone.
# ============================================================

model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
model.fit(X_train_processed, y_train)

print("\n" + "=" * 70)
print("MODEL TRAINING COMPLETE")
print("=" * 70)


# ============================================================
# EVALUATE MODEL
# ============================================================

y_pred = model.predict(X_test_processed)
y_prob = model.predict_proba(X_test_processed)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_prob)

print("\n" + "=" * 70)
print("MODEL PERFORMANCE")
print("=" * 70)
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-Score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")


# ============================================================
# SAVE MODEL AND PREPROCESSOR
# ============================================================

os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

joblib.dump(model, MODEL_PATH)
joblib.dump(preprocessor, PREPROCESSOR_PATH)

print("\n" + "=" * 70)
print("MODEL ARTIFACTS SAVED")
print("=" * 70)
print("Model:", MODEL_PATH)
print("Preprocessor:", PREPROCESSOR_PATH)
