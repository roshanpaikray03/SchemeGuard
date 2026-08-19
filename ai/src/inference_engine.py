from pathlib import Path
import numpy as np
import pandas as pd
import joblib


# ============================================================
# SCHEMEGUARD — REAL-TIME ML INFERENCE ENGINE V2
# ============================================================

BASE_PATH = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_PATH
    / "models"
    / "isolation_forest_v2.joblib"
)

SCALER_PATH = (
    BASE_PATH
    / "models"
    / "scaler_v2.joblib"
)


# ============================================================
# EXACT FEATURES USED DURING TRAINING
# ============================================================

FEATURES = [

    "age",
    "annual_income_inr",
    "benefit_amount_inr",
    "previous_benefits_count",

    "benefit_to_income_ratio",

    "approval_delay_days",
    "payment_delay_days",
    "total_processing_days",

    "household_beneficiary_count",
    "household_scheme_count",
    "household_bank_count",
    "household_phone_count",
    "household_address_count",

    "household_benefit_total",
    "household_average_benefit",
    "household_benefit_income_ratio",

    "shared_bank_count",
    "shared_phone_count",
    "shared_address_count",
    "shared_house_number_count",

    "cross_scheme_bank_connections",
    "cross_scheme_phone_connections",
    "cross_scheme_address_connections",

    "total_cross_scheme_connections",

    "multi_identifier_signal",

    "application_date_count",
    "household_application_date_count"
]


# ============================================================
# LOAD MODEL
# ============================================================

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"ML model not found:\n{MODEL_PATH}"
    )


if not SCALER_PATH.exists():

    raise FileNotFoundError(
        f"Scaler not found:\n{SCALER_PATH}"
    )


model = joblib.load(MODEL_PATH)

scaler = joblib.load(SCALER_PATH)


# ============================================================
# FEATURE PREPARATION
# ============================================================

def prepare_features(data: dict):

    row = {}

    for feature in FEATURES:

        value = data.get(
            feature,
            0
        )

        if value is None:

            value = 0

        row[feature] = value


    X = pd.DataFrame(
        [row],
        columns=FEATURES
    )


    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )


    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )


    X = X.fillna(0)


    return X


# ============================================================
# ML RISK SCORE
# ============================================================

def calculate_ml_risk(data: dict):

    X = prepare_features(data)


    # Standardization MUST match training.

    X_scaled = scaler.transform(X)


    # Isolation Forest prediction

    prediction = model.predict(
        X_scaled
    )[0]


    # Lower decision function =
    # more anomalous.

    decision = model.decision_function(
        X_scaled
    )[0]


    # Convert anomaly score into
    # a human-readable 0–100 risk score.

    risk_score = np.clip(
        (0.5 - decision) * 100,
        0,
        100
    )


    risk_score = round(
        float(risk_score),
        2
    )


    # Classification

    anomaly_prediction = (
        1
        if prediction == -1
        else 0
    )


    # Risk level

    if risk_score >= 70:

        risk_level = "HIGH"

    elif risk_score >= 40:

        risk_level = "MEDIUM"

    elif risk_score >= 15:

        risk_level = "LOW"

    else:

        risk_level = "NORMAL"


    return {

        "ml_risk_score":
            risk_score,

        "ml_risk_level":
            risk_level,

        "ml_anomaly_prediction":
            anomaly_prediction,

        "decision_function":
            round(
                float(decision),
                6
            )
    }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("SCHEMEGUARD — REAL-TIME INFERENCE ENGINE V2")
    print("=" * 70)

    print(
        f"\nModel loaded:"
        f"\n{MODEL_PATH}"
    )

    print(
        f"\nScaler loaded:"
        f"\n{SCALER_PATH}"
    )

    print(
        f"\nFeatures expected: {len(FEATURES)}"
    )

    print("\n✓ Inference engine ready.")