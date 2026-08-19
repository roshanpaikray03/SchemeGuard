import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


# ============================================================
# SCHEMEGUARD — ML MODEL V2
# ISOLATION FOREST
# ============================================================

BASE_PATH = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_PATH
    / "data"
    / "v2"
    / "SchemeGuard_Feature_Engineered_V2.csv"
)

MODEL_DIR = (
    BASE_PATH
    / "models"
)

OUTPUT_DIR = (
    BASE_PATH
    / "data"
    / "v2"
)

MODEL_PATH = (
    MODEL_DIR
    / "isolation_forest_v2.joblib"
)

SCALER_PATH = (
    MODEL_DIR
    / "scaler_v2.joblib"
)

OUTPUT_PATH = (
    OUTPUT_DIR
    / "SchemeGuard_ML_V2.csv"
)


print("=" * 70)
print("SCHEMEGUARD — ML MODEL V2")
print("ISOLATION FOREST")
print("=" * 70)


# ============================================================
# 1. LOAD DATA
# ============================================================

if not INPUT_PATH.exists():

    raise FileNotFoundError(
        f"\nDataset not found:\n{INPUT_PATH}"
    )


df = pd.read_csv(INPUT_PATH)

print(
    f"\nDataset loaded successfully!"
)

print(
    f"Dataset shape: {df.shape}"
)


# ============================================================
# 2. CREATE DIRECTORIES
# ============================================================

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 3. SELECT ML FEATURES
# ============================================================

# IMPORTANT:
#
# We intentionally DO NOT use:
#
# - beneficiary_id
# - name
# - phone_number
# - phone_hash
# - bank_account_number
# - bank_account_token
# - address
# - synthetic_anomaly
# - synthetic_anomaly_type
# - source_dataset
#
# We also don't use graph/rule outputs.
#
# This prevents data leakage and allows the ML model
# to independently discover unusual patterns.

FEATURES = [

    # --------------------------------------------------------
    # Demographic / financial
    # --------------------------------------------------------

    "age",

    "annual_income_inr",

    "benefit_amount_inr",

    "previous_benefits_count",

    "benefit_to_income_ratio",


    # --------------------------------------------------------
    # Processing behaviour
    # --------------------------------------------------------

    "approval_delay_days",

    "payment_delay_days",

    "total_processing_days",


    # --------------------------------------------------------
    # Household structure
    # --------------------------------------------------------

    "household_beneficiary_count",

    "household_scheme_count",

    "household_bank_count",

    "household_phone_count",

    "household_address_count",

    "household_benefit_total",

    "household_average_benefit",

    "household_benefit_income_ratio",


    # --------------------------------------------------------
    # Shared identity signals
    # --------------------------------------------------------

    "shared_bank_count",

    "shared_phone_count",

    "shared_address_count",

    "shared_house_number_count",


    # --------------------------------------------------------
    # Cross-scheme relationships
    # --------------------------------------------------------

    "cross_scheme_bank_connections",

    "cross_scheme_phone_connections",

    "cross_scheme_address_connections",

    "total_cross_scheme_connections",

    "multi_identifier_signal",


    # --------------------------------------------------------
    # Temporal activity
    # --------------------------------------------------------

    "application_date_count",

    "household_application_date_count",

]


print("\n" + "=" * 70)
print("FEATURES SELECTED FOR ML")
print("=" * 70)


for i, feature in enumerate(
    FEATURES,
    start=1
):

    print(
        f"{i:2}. {feature}"
    )


# ============================================================
# 4. VERIFY FEATURES
# ============================================================

missing_features = [
    feature
    for feature in FEATURES
    if feature not in df.columns
]


if missing_features:

    raise ValueError(
        "\nMissing ML features:\n"
        +
        "\n".join(missing_features)
    )


X = df[FEATURES].copy()


print(
    f"\nFeature matrix shape: {X.shape}"
)


# ============================================================
# 5. HANDLE INVALID VALUES
# ============================================================

print("\n" + "=" * 70)
print("DATA VALIDATION")
print("=" * 70)


X = X.replace(
    [np.inf, -np.inf],
    np.nan
)


missing_before = (
    X.isnull()
    .sum()
    .sum()
)


print(
    f"Missing values before cleaning: "
    f"{missing_before}"
)


if missing_before > 0:

    X = X.fillna(
        X.median()
    )


missing_after = (
    X.isnull()
    .sum()
    .sum()
)


print(
    f"Missing values after cleaning: "
    f"{missing_after}"
)


if not np.isfinite(
    X.to_numpy()
).all():

    raise ValueError(
        "Feature matrix still contains "
        "non-finite values."
    )


print(
    "✓ Feature matrix valid."
)


# ============================================================
# 6. STANDARDIZATION
# ============================================================

print("\n" + "=" * 70)
print("FEATURE STANDARDIZATION")
print("=" * 70)


scaler = StandardScaler()

X_scaled = scaler.fit_transform(
    X
)


print(
    "✓ Features standardized."
)


# ============================================================
# 7. TRAIN ISOLATION FOREST
# ============================================================

print("\n" + "=" * 70)
print("TRAINING ISOLATION FOREST")
print("=" * 70)


model = IsolationForest(

    n_estimators=300,

    contamination=0.10,

    random_state=42,

    n_jobs=-1

)


model.fit(
    X_scaled
)


print(
    "✓ Model training completed."
)


# ============================================================
# 8. RAW MODEL OUTPUT
# ============================================================

decision_scores = (
    model.decision_function(
        X_scaled
    )
)


predictions = (
    model.predict(
        X_scaled
    )
)


# Isolation Forest:
#
#  1  = normal
# -1  = anomaly


df["ml_anomaly_prediction"] = (
    predictions == -1
).astype(int)


# ============================================================
# 9. CONVERT TO RISK SCORE
# ============================================================

# Lower decision_function values
# indicate more anomalous observations.

min_score = (
    decision_scores.min()
)

max_score = (
    decision_scores.max()
)


if max_score == min_score:

    risk_score = np.zeros(
        len(decision_scores)
    )

else:

    risk_score = (
        max_score
        -
        decision_scores
    )

    risk_score = (
        risk_score
        /
        risk_score.max()
        *
        100
    )


df["ml_risk_score"] = (
    risk_score
    .clip(0, 100)
    .round(2)
)


# ============================================================
# 10. ML RISK LEVEL
# ============================================================

def classify_ml_risk(score):

    if score >= 70:

        return "HIGH"

    elif score >= 40:

        return "MEDIUM"

    elif score > 0:

        return "LOW"

    else:

        return "NORMAL"


df["ml_risk_level"] = (
    df["ml_risk_score"]
    .apply(classify_ml_risk)
)


# ============================================================
# 11. MODEL DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("ML PREDICTION DISTRIBUTION")
print("=" * 70)


print(
    df["ml_anomaly_prediction"]
    .value_counts()
    .rename(
        {
            0: "Normal",
            1: "Anomaly"
        }
    )
)


print("\nML risk levels:")


print(
    df["ml_risk_level"]
    .value_counts()
)


# ============================================================
# 12. RISK STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("ML RISK SCORE STATISTICS")
print("=" * 70)


print(
    df["ml_risk_score"]
    .describe()
)


# ============================================================
# 13. TOP ML RISK RECORDS
# ============================================================

print("\n" + "=" * 70)
print("TOP ML RISK RECORDS")
print("=" * 70)


display_columns = [

    "beneficiary_id",

    "household_id",

    "scheme_name",

    "ml_risk_score",

    "ml_risk_level",

    "ml_anomaly_prediction",

]


top_records = (
    df[display_columns]
    .sort_values(
        "ml_risk_score",
        ascending=False
    )
    .head(25)
)


print(
    top_records
    .to_string(index=False)
)


# ============================================================
# 14. OPTIONAL SYNTHETIC LABEL ANALYSIS
# ============================================================

# IMPORTANT:
#
# The synthetic anomaly columns are NOT used for training.
#
# They are only used here for diagnostic evaluation.
#
# This helps us understand whether the model is discovering
# patterns that correspond to the synthetic test anomalies.

if "synthetic_anomaly" in df.columns:

    print("\n" + "=" * 70)
    print("DIAGNOSTIC ANALYSIS")
    print("=" * 70)


    print(
        "\nSynthetic anomaly distribution:"
    )

    print(
        df["synthetic_anomaly"]
        .value_counts()
    )


    print(
        "\nAverage ML risk by synthetic class:"
    )

    print(
        df.groupby(
            "synthetic_anomaly"
        )["ml_risk_score"]
        .agg(
            [
                "count",
                "mean",
                "median",
                "min",
                "max"
            ]
        )
    )


# ============================================================
# 15. SAVE MODEL
# ============================================================

joblib.dump(
    model,
    MODEL_PATH
)


# ============================================================
# 16. SAVE SCALER
# ============================================================

joblib.dump(
    scaler,
    SCALER_PATH
)


# ============================================================
# 17. SAVE RESULTS
# ============================================================

df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# 18. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("ML MODEL V2 COMPLETED")
print("=" * 70)


print(
    "\nModel saved:"
)

print(
    MODEL_PATH
)


print(
    "\nScaler saved:"
)

print(
    SCALER_PATH
)


print(
    "\nResults saved:"
)

print(
    OUTPUT_PATH
)


print(
    f"\nFinal dataset shape: {df.shape}"
)