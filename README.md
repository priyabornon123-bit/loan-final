# Loan Approval Prediction (SVM + SMOTE)

A machine learning pipeline built in Google Colab / Python to predict loan approval status (`Loan_Status (Approved)`) using a Support Vector Machine (`SVC`) classifier, custom `ColumnTransformer` preprocessing, and **SMOTE** oversampling to address class imbalance.

## Overview

- **Dataset:** `loan_approved.csv` (614 total records across the 80/20 split: 491 training rows, 123 test rows)
- **Target:** `Loan_Status (Approved)` (`Y` / `N`)
- **Imbalance Handling:** `SMOTE()` (expanded training set from **491** to **674** samples)
- **Models Evaluated:**
  - Default `SVC()` — **69.92%** test accuracy
  - Tuned `SVC(C=60, gamma='scale', kernel='rbf')` — **79.67%** test accuracy
- **Saved Artifact:** `svc_model.pkl`

## Dataset Features

| Column | Type | Missing Values (Before Imputation) | Imputation Strategy |
| :--- | :--- | :--- | :--- |
| `Loan_ID` | ID | 0 | — |
| `Gender` | Categorical | 13 | `'Male'` |
| `Married` | Categorical | 3 | `'Yes'` |
| `Dependents` | Categorical | 15 | `'0'` |
| `Education` | Categorical | 0 | — |
| `Self_Employed` | Categorical | 32 | `'No'` |
| `ApplicantIncome` | Numeric | 0 | — |
| `CoapplicantIncome` | Numeric | 0 | — |
| `LoanAmount` | Numeric | 22 | Median |
| `Loan_Amount_Term` | Numeric | 14 | `360` |
| `Credit_History` | Numeric | 50 | `0.0` |
| `Property_Area` | Categorical | 0 | — |
| `Loan_Status (Approved)` | Target | 0 | — |

## Pipeline & Preprocessing

The notebook loads a serialized preprocessing pipeline (`svmprepropick .pkl`, a scikit-learn `ColumnTransformer`) alongside custom helpers that must be present in scope before unpickling:

- **Custom Transformers / Encoders:**
  - `ModifiedLabelEncoder` (subclass of `LabelEncoder` reshaping output to `(-1, 1)`)
  - `divide_by_12` (used in a `FunctionTransformer` on `Loan_Amount_Term`)
  - `same` (passthrough `FunctionTransformer` on `Credit_History`)
- **Feature Transformations:**
  - `OneHotEncoder` on `Self_Employed`, `Property_Area`, `Gender`
  - `ModifiedLabelEncoder` on `Married` and `Loan_Status (Approved)`
  - `StandardScaler` on `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`
  - `OrdinalEncoder` on `Dependents` (`['0', '1', '2', '3+']`) and `Education` (`['Not Graduate', 'Graduate']`)

## Results

Training class distribution (before SMOTE): `Y: 337`, `N: 154`.

| Model | Configuration | Test Accuracy | Confusion Matrix |
| :--- | :--- | :--- | :--- |
| Baseline SVM | `SVC()` | `0.6992` | `[[4, 34], [3, 82]]` |
| Tuned SVM | `SVC(C=60, gamma='scale', kernel='rbf')` | `0.7967` | — |

*(Note: A hyperparameter grid for `linear`, `rbf`, and `poly` kernels is defined in the notebook, though the final saved model uses the manually specified `C=60`, `kernel='rbf'`, `gamma='scale'` configuration.)*

## Project Structure

```text
.
├── loan_approval_svm.ipynb   # Training, preprocessing, SMOTE, evaluation, and export
├── loan_approved.csv         # Input dataset (referenced at /content/loan_approved.csv)
├── svmprepropick .pkl        # Pre-fitted/serialized ColumnTransformer preprocessor
├── svc_model.pkl             # Exported SVC model (pickle)
└── README.md
