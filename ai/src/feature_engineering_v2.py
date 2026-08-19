import pandas as pd
from pathlib import Path


# ============================================================
# SCHEMEGUARD — FEATURE ENGINEERING V2
# ============================================================

BASE_PATH = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_PATH
    / "data"
    / "raw"
    / "SchemeGuard_Beneficiary_V2.csv"
)

OUTPUT_DIR = (
    BASE_PATH
    / "data"
    / "v2"
)

OUTPUT_PATH = (
    OUTPUT_DIR
    / "SchemeGuard_Feature_Engineered_V2.csv"
)


print("=" * 70)
print("SCHEMEGUARD — FEATURE ENGINEERING V2")
print("=" * 70)


# ============================================================
# 1. LOAD DATASET
# ============================================================

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"\nDataset not found:\n{INPUT_PATH}"
    )

df = pd.read_csv(INPUT_PATH)

print(f"\nDataset loaded successfully!")
print(f"Original shape: {df.shape}")


# ============================================================
# 2. CREATE OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 3. CONVERT DATE COLUMNS
# ============================================================

date_columns = [
    "application_date",
    "approval_date",
    "payment_date"
]

for column in date_columns:

    df[column] = pd.to_datetime(
        df[column],
        errors="coerce"
    )


# ============================================================
# 4. DATE / PROCESSING FEATURES
# ============================================================

df["approval_delay_days"] = (
    df["approval_date"]
    - df["application_date"]
).dt.days


df["payment_delay_days"] = (
    df["payment_date"]
    - df["approval_date"]
).dt.days


df["total_processing_days"] = (
    df["payment_date"]
    - df["application_date"]
).dt.days


# ============================================================
# 5. BENEFIT / INCOME FEATURES
# ============================================================

df["benefit_to_income_ratio"] = (
    df["benefit_amount_inr"]
    /
    df["annual_income_inr"].replace(0, 1)
)


# ============================================================
# 6. ENTITY USAGE COUNTS
# ============================================================

entity_columns = {

    "address":
        "address_usage_count",

    "bank_account_token":
        "bank_account_usage_count",

    "phone_hash":
        "phone_usage_count",

    "house_number":
        "house_number_usage_count",

    "household_id":
        "household_usage_count",

    "pincode":
        "pincode_usage_count",

    "scheme_name":
        "scheme_usage_count"
}


for source_column, new_column in entity_columns.items():

    counts = (
        df[source_column]
        .value_counts()
    )

    df[new_column] = (
        df[source_column]
        .map(counts)
    )


# ============================================================
# 7. HOUSEHOLD INTELLIGENCE
# ============================================================

household_group = (
    df.groupby("household_id")
)


# ------------------------------------------------------------
# Number of beneficiaries in household
# ------------------------------------------------------------

household_size = (
    household_group
    .size()
)

df["household_beneficiary_count"] = (
    df["household_id"]
    .map(household_size)
)


# ------------------------------------------------------------
# Number of schemes used by household
# ------------------------------------------------------------

household_scheme_count = (
    household_group["scheme_name"]
    .nunique()
)

df["household_scheme_count"] = (
    df["household_id"]
    .map(household_scheme_count)
)


# ------------------------------------------------------------
# Number of bank accounts in household
# ------------------------------------------------------------

household_bank_count = (
    household_group["bank_account_token"]
    .nunique()
)

df["household_bank_count"] = (
    df["household_id"]
    .map(household_bank_count)
)


# ------------------------------------------------------------
# Number of phones in household
# ------------------------------------------------------------

household_phone_count = (
    household_group["phone_hash"]
    .nunique()
)

df["household_phone_count"] = (
    df["household_id"]
    .map(household_phone_count)
)


# ------------------------------------------------------------
# Number of addresses in household
# ------------------------------------------------------------

household_address_count = (
    household_group["address"]
    .nunique()
)

df["household_address_count"] = (
    df["household_id"]
    .map(household_address_count)
)


# ------------------------------------------------------------
# Total benefit received by household
# ------------------------------------------------------------

household_benefit_total = (
    household_group["benefit_amount_inr"]
    .sum()
)

df["household_benefit_total"] = (
    df["household_id"]
    .map(household_benefit_total)
)


# ------------------------------------------------------------
# Average benefit in household
# ------------------------------------------------------------

household_benefit_mean = (
    household_group["benefit_amount_inr"]
    .mean()
)

df["household_average_benefit"] = (
    df["household_id"]
    .map(household_benefit_mean)
)


# ------------------------------------------------------------
# Household head count
# ------------------------------------------------------------

head_indicator = (
    df["relationship_to_head"]
    .eq("Household Head")
    .astype(int)
)

household_head_count = (
    head_indicator
    .groupby(df["household_id"])
    .sum()
)

df["household_head_count"] = (
    df["household_id"]
    .map(household_head_count)
)


# ============================================================
# 8. SHARED IDENTIFIER FEATURES
# ============================================================

df["shared_bank_count"] = (
    df["bank_account_usage_count"] - 1
)


df["shared_phone_count"] = (
    df["phone_usage_count"] - 1
)


df["shared_address_count"] = (
    df["address_usage_count"] - 1
)


df["shared_house_number_count"] = (
    df["house_number_usage_count"] - 1
)


# ============================================================
# 9. CROSS-SCHEME RELATIONSHIPS
# ============================================================

print("\nCalculating cross-scheme relationships...")


def count_cross_scheme_connections(
    current_row,
    column
):

    matching = df[
        (df[column] == current_row[column])
        &
        (
            df["beneficiary_id"]
            != current_row["beneficiary_id"]
        )
        &
        (
            df["scheme_name"]
            != current_row["scheme_name"]
        )
    ]

    return len(matching)


# ------------------------------------------------------------
# Shared bank + different scheme
# ------------------------------------------------------------

df["cross_scheme_bank_connections"] = df.apply(
    lambda row:
        count_cross_scheme_connections(
            row,
            "bank_account_token"
        ),
    axis=1
)


# ------------------------------------------------------------
# Shared phone + different scheme
# ------------------------------------------------------------

df["cross_scheme_phone_connections"] = df.apply(
    lambda row:
        count_cross_scheme_connections(
            row,
            "phone_hash"
        ),
    axis=1
)


# ------------------------------------------------------------
# Shared address + different scheme
# ------------------------------------------------------------

df["cross_scheme_address_connections"] = df.apply(
    lambda row:
        count_cross_scheme_connections(
            row,
            "address"
        ),
    axis=1
)


# ------------------------------------------------------------
# Total cross-scheme connections
# ------------------------------------------------------------

df["total_cross_scheme_connections"] = (
    df["cross_scheme_bank_connections"]
    +
    df["cross_scheme_phone_connections"]
    +
    df["cross_scheme_address_connections"]
)


# ============================================================
# 10. MULTI-IDENTIFIER SIGNAL
# ============================================================

df["multi_identifier_signal"] = (

    (df["shared_bank_count"] > 0)
    .astype(int)

    +

    (df["shared_phone_count"] > 0)
    .astype(int)

    +

    (df["shared_address_count"] > 0)
    .astype(int)
)


# ============================================================
# 11. APPLICATION DATE ACTIVITY
# ============================================================

application_date_count = (
    df["application_date"]
    .dt.date
    .value_counts()
)

df["application_date_count"] = (
    df["application_date"]
    .dt.date
    .map(application_date_count)
)


# ============================================================
# 12. HOUSEHOLD APPLICATION ACTIVITY
# ============================================================

household_application_dates = (
    df.groupby("household_id")[
        "application_date"
    ]
    .transform("nunique")
)

df["household_application_date_count"] = (
    household_application_dates
)


# ============================================================
# 13. PREVIOUS BENEFIT SIGNAL
# ============================================================

df["previous_benefits_signal"] = (
    df["previous_benefits_count"]
    .clip(lower=0)
)


# ============================================================
# 14. BENEFIT PER HOUSEHOLD MEMBER
# ============================================================

df["benefit_per_household_member"] = (
    df["household_benefit_total"]
    /
    df["household_beneficiary_count"]
)


# ============================================================
# 15. HOUSEHOLD TOTAL INCOME
# ============================================================

household_income_total = (
    df.groupby("household_id")[
        "annual_income_inr"
    ]
    .sum()
)

df["household_income_total"] = (
    df["household_id"]
    .map(household_income_total)
)


# ============================================================
# 16. HOUSEHOLD BENEFIT / INCOME RATIO
# ============================================================

df["household_benefit_income_ratio"] = (
    df["household_benefit_total"]
    /
    df["household_income_total"]
    .replace(0, 1)
)


# ============================================================
# 17. DATA CONSISTENCY CHECKS
# ============================================================

df["approval_before_application"] = (
    df["approval_date"]
    <
    df["application_date"]
).astype(int)


df["payment_before_approval"] = (
    df["payment_date"]
    <
    df["approval_date"]
).astype(int)


# ============================================================
# 18. GENERATE FEATURE LIST
# ============================================================

generated_features = [

    "approval_delay_days",

    "payment_delay_days",

    "total_processing_days",

    "benefit_to_income_ratio",

    "address_usage_count",

    "bank_account_usage_count",

    "phone_usage_count",

    "house_number_usage_count",

    "household_usage_count",

    "pincode_usage_count",

    "scheme_usage_count",

    "household_beneficiary_count",

    "household_scheme_count",

    "household_bank_count",

    "household_phone_count",

    "household_address_count",

    "household_benefit_total",

    "household_average_benefit",

    "household_head_count",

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

    "household_application_date_count",

    "previous_benefits_signal",

    "benefit_per_household_member",

    "household_income_total",

    "household_benefit_income_ratio"
]


# ============================================================
# 19. DISPLAY GENERATED FEATURES
# ============================================================

print("\n" + "=" * 70)
print("GENERATED FEATURES")
print("=" * 70)


for feature in generated_features:

    print(f"\n{feature}")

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
# 20. DATE CONSISTENCY CHECK
# ============================================================

print("\n" + "=" * 70)
print("DATE CONSISTENCY CHECK")
print("=" * 70)


print(
    "Approval before application:",
    df["approval_before_application"].sum()
)


print(
    "Payment before approval:",
    df["payment_before_approval"].sum()
)


# ============================================================
# 21. HOUSEHOLD RELATIONSHIP SIGNALS
# ============================================================

print("\n" + "=" * 70)
print("HOUSEHOLD RELATIONSHIP SIGNALS")
print("=" * 70)


print(
    "\nHouseholds with multiple beneficiaries:",
    (
        df["household_beneficiary_count"] > 1
    ).sum()
)


print(
    "Records belonging to multi-beneficiary households:",
    (
        df["household_beneficiary_count"] > 1
    ).sum()
)


print(
    "Households using multiple schemes:",
    (
        df["household_scheme_count"] > 1
    ).sum()
)


print(
    "Records with shared bank account:",
    (
        df["shared_bank_count"] > 0
    ).sum()
)


print(
    "Records with shared phone:",
    (
        df["shared_phone_count"] > 0
    ).sum()
)


print(
    "Records with shared address:",
    (
        df["shared_address_count"] > 0
    ).sum()
)


print(
    "Records with cross-scheme connections:",
    (
        df["total_cross_scheme_connections"] > 0
    ).sum()
)


print(
    "Records with multiple identifier signals:",
    (
        df["multi_identifier_signal"] >= 2
    ).sum()
)


# ============================================================
# 22. TOP RELATIONSHIP SIGNALS
# ============================================================

print("\n" + "=" * 70)
print("TOP RELATIONSHIP SIGNALS")
print("=" * 70)


for feature in [
    "shared_bank_count",
    "shared_phone_count",
    "shared_address_count",
    "total_cross_scheme_connections",
    "multi_identifier_signal"
]:

    print(
        f"\n--- {feature} ---"
    )

    print(
        df[feature]
        .value_counts()
        .sort_index()
        .head(15)
    )


# ============================================================
# 23. SAVE PROCESSED DATASET
# ============================================================

df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# 24. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("FEATURE ENGINEERING V2 COMPLETED")
print("=" * 70)


print(
    f"\nSaved processed dataset to:"
)


print(
    OUTPUT_PATH
)


print(
    f"\nNew shape: {df.shape}"
)