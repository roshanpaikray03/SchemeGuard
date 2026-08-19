import pandas as pd
from pathlib import Path


# ============================================================
# SCHEMEGUARD — GRAPH ENGINE V3
# HOUSEHOLD-AWARE RELATIONSHIP ENGINE
# ============================================================

BASE_PATH = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_PATH
    / "data"
    / "v2"
    / "SchemeGuard_Feature_Engineered_V2.csv"
)

OUTPUT_PATH = (
    BASE_PATH
    / "data"
    / "v2"
    / "SchemeGuard_Graph_V3.csv"
)


print("=" * 70)
print("SCHEMEGUARD — GRAPH ENGINE V3")
print("HOUSEHOLD-AWARE RELATIONSHIP ENGINE")
print("=" * 70)


# ============================================================
# 1. LOAD DATASET
# ============================================================

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"\nDataset not found:\n{INPUT_PATH}"
    )

df = pd.read_csv(INPUT_PATH)

print("\nDataset loaded successfully!")
print(f"Records: {len(df)}")


# ============================================================
# 2. BASIC CONNECTION COUNTS
# ============================================================

def connection_count(column):

    counts = df[column].value_counts()

    return (
        df[column]
        .map(counts)
        .fillna(1)
        .astype(int)
        - 1
    ).clip(lower=0)


print("\nBuilding relationship connections...")


df["shared_bank"] = connection_count(
    "bank_account_token"
)

df["shared_phone"] = connection_count(
    "phone_hash"
)

df["shared_address"] = connection_count(
    "address"
)

df["shared_house_number"] = connection_count(
    "house_number"
)

df["shared_household"] = connection_count(
    "household_id"
)


# ============================================================
# 3. DETERMINE WHETHER CONNECTION IS WITHIN HOUSEHOLD
# ============================================================

def outside_household_connections(
    identifier_column
):

    # Create identifier → set of households

    identifier_households = (
        df.groupby(identifier_column)["household_id"]
        .nunique()
    )

    # Number of other beneficiaries sharing identifier
    total_connections = connection_count(
        identifier_column
    )

    # If identifier occurs across multiple households,
    # it is more suspicious than normal household sharing.

    household_count = (
        df[identifier_column]
        .map(identifier_households)
        .fillna(1)
    )

    outside_signal = (
        (
            household_count > 1
        )
        &
        (
            total_connections > 0
        )
    ).astype(int)

    return outside_signal


df["bank_cross_household"] = (
    outside_household_connections(
        "bank_account_token"
    )
)

df["phone_cross_household"] = (
    outside_household_connections(
        "phone_hash"
    )

)


# ============================================================
# 4. CROSS-SCHEME RELATIONSHIPS
# ============================================================

print(
    "Calculating cross-scheme relationships..."
)


def cross_scheme_count(
    identifier_column
):

    # For each identifier, count how many
    # different schemes are associated with it.

    scheme_count = (
        df.groupby(identifier_column)["scheme_name"]
        .nunique()
    )

    return (
        df[identifier_column]
        .map(scheme_count)
        .fillna(1)
        .astype(int)
        - 1
    ).clip(lower=0)


df["bank_cross_scheme"] = (
    cross_scheme_count(
        "bank_account_token"
    )
)

df["phone_cross_scheme"] = (
    cross_scheme_count(
        "phone_hash"
    )

)

df["address_cross_scheme"] = (
    cross_scheme_count(
        "address"
    )
)


# ============================================================
# 5. HOUSEHOLD-AWARE CLASSIFICATION
# ============================================================

print(
    "Classifying relationship patterns..."
)


# ------------------------------------------------------------
# NORMAL HOUSEHOLD SHARING
# ------------------------------------------------------------

df["normal_household_relationship"] = (

    (
        df["shared_address"] > 0
    )

    &

    (
        df["shared_household"] > 0
    )

    &

    (
        df["bank_cross_household"] == 0
    )

    &

    (
        df["phone_cross_household"] == 0
    )

).astype(int)


# ------------------------------------------------------------
# SHARED BANK WITHIN HOUSEHOLD
# ------------------------------------------------------------

df["household_shared_bank"] = (

    (
        df["shared_bank"] > 0
    )

    &

    (
        df["bank_cross_household"] == 0
    )

).astype(int)


# ------------------------------------------------------------
# SHARED PHONE WITHIN HOUSEHOLD
# ------------------------------------------------------------

df["household_shared_phone"] = (

    (
        df["shared_phone"] > 0
    )

    &

    (
        df["phone_cross_household"] == 0
    )

).astype(int)


# ------------------------------------------------------------
# SUSPICIOUS BANK CONNECTION
# ------------------------------------------------------------

df["suspicious_bank_connection"] = (

    (
        df["bank_cross_household"] == 1
    )

    &

    (
        df["bank_cross_scheme"] > 0
    )

).astype(int)


# ------------------------------------------------------------
# SUSPICIOUS PHONE CONNECTION
# ------------------------------------------------------------

df["suspicious_phone_connection"] = (

    (
        df["phone_cross_household"] == 1
    )

    &

    (
        df["phone_cross_scheme"] > 0
    )

).astype(int)


# ============================================================
# 6. MULTI-IDENTIFIER SUSPICION
# ============================================================

df["suspicious_identifier_count"] = (

    df["suspicious_bank_connection"]

    +

    df["suspicious_phone_connection"]

)


# Strong independent relationship signal

df["multiple_suspicious_identifiers"] = (

    df["suspicious_identifier_count"] >= 2
).astype(int)


# ============================================================
# 7. GRAPH RISK SCORE
# ============================================================

print(
    "Calculating household-aware graph score..."
)


# ------------------------------------------------------------
# Base suspicious relationship score
# ------------------------------------------------------------

df["graph_raw_score"] = (

    # Strongest signals
    df["suspicious_bank_connection"] * 35

    +

    df["suspicious_phone_connection"] * 35

    +

    # Multiple independent suspicious identifiers
    df["multiple_suspicious_identifiers"] * 20

    +

    # Cross-scheme bank relationship
    (
        (
            df["bank_cross_scheme"] > 0
        )
        &
        (
            df["bank_cross_household"] == 1
        )
    ).astype(int) * 10

    +

    # Cross-scheme phone relationship
    (
        (
            df["phone_cross_scheme"] > 0
        )
        &
        (
            df["phone_cross_household"] == 1
        )
    ).astype(int) * 10

)


# ============================================================
# 8. ADDRESS AS SUPPORTING EVIDENCE
# ============================================================

# Address alone is NOT treated as suspicious.
#
# It can only add a small amount of supporting evidence
# when a stronger suspicious identifier already exists.

address_support = (

    (
        df["shared_address"] > 0
    )

    &

    (
        df["suspicious_identifier_count"] > 0
    )

).astype(int)


df["graph_raw_score"] += (
    address_support * 5
)


# ============================================================
# 9. HOUSE NUMBER AS SUPPORTING EVIDENCE
# ============================================================

house_support = (

    (
        df["shared_house_number"] > 0
    )

    &

    (
        df["suspicious_identifier_count"] > 0
    )

).astype(int)


df["graph_raw_score"] += (
    house_support * 3
)


# ============================================================
# 10. NORMAL HOUSEHOLD PROTECTION
# ============================================================

# If all relationships are normal household relationships
# and there is no suspicious bank/phone relationship,
# do NOT generate a high graph score.

normal_household_mask = (

    (
        df["normal_household_relationship"] == 1
    )

    &

    (
        df["suspicious_identifier_count"] == 0
    )

)


df.loc[
    normal_household_mask,
    "graph_raw_score"
] = 0


# ============================================================
# 11. NORMALIZE TO 0–100
# ============================================================

max_score = (
    df["graph_raw_score"]
    .max()
)

if max_score > 0:

    df["graph_risk_score"] = (
        df["graph_raw_score"]
        /
        max_score
        *
        100
    )

else:

    df["graph_risk_score"] = 0


df["graph_risk_score"] = (
    df["graph_risk_score"]
    .clip(0, 100)
    .round(2)
)


# ============================================================
# 12. RISK LEVEL
# ============================================================

def classify_risk(score):

    if score >= 70:
        return "HIGH"

    elif score >= 40:
        return "MEDIUM"

    elif score > 0:
        return "LOW"

    else:
        return "NORMAL"


df["graph_risk_level"] = (
    df["graph_risk_score"]
    .apply(classify_risk)
)


# ============================================================
# 13. GRAPH EXPLANATIONS
# ============================================================

def generate_reason(row):

    reasons = []


    if row["suspicious_bank_connection"]:

        reasons.append(
            "Bank account shared across households"
        )


    if row["suspicious_phone_connection"]:

        reasons.append(
            "Phone shared across households"
        )


    if row["bank_cross_scheme"] > 0:

        if row["bank_cross_household"]:

            reasons.append(
                "Bank linked across schemes and households"
            )


    if row["phone_cross_scheme"] > 0:

        if row["phone_cross_household"]:

            reasons.append(
                "Phone linked across schemes and households"
            )


    if row["multiple_suspicious_identifiers"]:

        reasons.append(
            "Multiple suspicious identifiers"
        )


    if (
        row["shared_address"] > 0
        and
        row["suspicious_identifier_count"] > 0
    ):

        reasons.append(
            "Shared address provides supporting evidence"
        )


    if not reasons:

        if row["normal_household_relationship"]:

            return (
                "Normal household relationship"
            )

        return (
            "No significant suspicious graph relationship"
        )


    return " | ".join(reasons)


df["graph_risk_reasons"] = (
    df.apply(
        generate_reason,
        axis=1
    )
)


# ============================================================
# 14. STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("GRAPH V3 STATISTICS")
print("=" * 70)


statistics = [

    "shared_bank",

    "shared_phone",

    "shared_address",

    "shared_house_number",

    "shared_household",

    "bank_cross_household",

    "phone_cross_household",

    "bank_cross_scheme",

    "phone_cross_scheme",

    "address_cross_scheme",

    "suspicious_identifier_count",

    "multiple_suspicious_identifiers",

    "graph_raw_score",

    "graph_risk_score"
]


for feature in statistics:

    print(
        f"\n{feature}"
    )

    print(
        f"  Minimum : "
        f"{df[feature].min()}"
    )

    print(
        f"  Maximum : "
        f"{df[feature].max()}"
    )

    print(
        f"  Mean    : "
        f"{df[feature].mean():.3f}"
    )

    print(
        f"  Median  : "
        f"{df[feature].median():.3f}"
    )


# ============================================================
# 15. RELATIONSHIP CLASSIFICATION
# ============================================================

print("\n" + "=" * 70)
print("RELATIONSHIP CLASSIFICATION")
print("=" * 70)


print(
    "\nNormal household relationships:",
    df["normal_household_relationship"].sum()
)


print(
    "Household-shared bank:",
    df["household_shared_bank"].sum()
)


print(
    "Household-shared phone:",
    df["household_shared_phone"].sum()
)


print(
    "Suspicious bank connections:",
    df["suspicious_bank_connection"].sum()
)


print(
    "Suspicious phone connections:",
    df["suspicious_phone_connection"].sum()
)


print(
    "Multiple suspicious identifiers:",
    df["multiple_suspicious_identifiers"].sum()
)


# ============================================================
# 16. RISK DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("GRAPH V3 RISK DISTRIBUTION")
print("=" * 70)


print(
    df["graph_risk_level"]
    .value_counts()
)


# ============================================================
# 17. TOP GRAPH RISKS
# ============================================================

print("\n" + "=" * 70)
print("TOP GRAPH V3 RISK RECORDS")
print("=" * 70)


display_columns = [

    "beneficiary_id",

    "household_id",

    "scheme_name",

    "shared_bank",

    "shared_phone",

    "shared_address",

    "bank_cross_household",

    "phone_cross_household",

    "bank_cross_scheme",

    "phone_cross_scheme",

    "suspicious_identifier_count",

    "graph_risk_score",

    "graph_risk_level",

    "graph_risk_reasons"
]


top_records = (
    df[display_columns]
    .sort_values(
        "graph_risk_score",
        ascending=False
    )
    .head(25)
)


print(
    top_records
    .to_string(index=False)
)


# ============================================================
# 18. SAVE
# ============================================================

df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# 19. COMPLETED
# ============================================================

print("\n" + "=" * 70)
print("GRAPH ENGINE V3 COMPLETED")
print("=" * 70)

print(
    "\nSaved to:"
)

print(
    OUTPUT_PATH
)

print(
    f"\nFinal shape: {df.shape}"
)