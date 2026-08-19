import pandas as pd
from pathlib import Path


# ============================================================
# SCHEMEGUARD — RULE ENGINE V2
# ============================================================

BASE_PATH = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_PATH
    / "data"
    / "v2"
    / "SchemeGuard_Graph_V3.csv"
)

OUTPUT_PATH = (
    BASE_PATH
    / "data"
    / "v2"
    / "SchemeGuard_Rules_V2.csv"
)


print("=" * 70)
print("SCHEMEGUARD — RULE ENGINE V2")
print("=" * 70)


# ============================================================
# 1. LOAD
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
    f"Records: {len(df)}"
)


# ============================================================
# 2. RULE SCORE INITIALIZATION
# ============================================================

df["rule_risk_score"] = 0.0

df["rule_count"] = 0

df["rule_reasons"] = ""


# ============================================================
# 3. HELPER FUNCTION
# ============================================================

def add_rule(
    mask,
    score,
    reason
):

    global df

    df.loc[
        mask,
        "rule_risk_score"
    ] += score

    df.loc[
        mask,
        "rule_count"
    ] += 1

    current = (
        df.loc[
            mask,
            "rule_reasons"
        ]
    )

    df.loc[
        mask,
        "rule_reasons"
    ] = current.apply(
        lambda x:
            reason
            if not x
            else x + " | " + reason
    )


# ============================================================
# 4. STRONG IDENTITY RULES
# ============================================================

print(
    "\nApplying identity relationship rules..."
)


# ------------------------------------------------------------
# Shared bank across households
# ------------------------------------------------------------

rule_shared_bank = (
    df["bank_cross_household"] > 0
)


add_rule(
    rule_shared_bank,
    40,
    "Bank account shared across households"
)


# ------------------------------------------------------------
# Shared phone across households
# ------------------------------------------------------------

rule_shared_phone = (
    df["phone_cross_household"] > 0
)


add_rule(
    rule_shared_phone,
    40,
    "Phone shared across households"
)


# ------------------------------------------------------------
# Bank linked across schemes
# ------------------------------------------------------------

rule_bank_cross_scheme = (
    (df["bank_cross_scheme"] > 0)
    &
    (df["bank_cross_household"] > 0)
)


add_rule(
    rule_bank_cross_scheme,
    15,
    "Bank linked across households and schemes"
)


# ------------------------------------------------------------
# Phone linked across schemes
# ------------------------------------------------------------

rule_phone_cross_scheme = (
    (df["phone_cross_scheme"] > 0)
    &
    (df["phone_cross_household"] > 0)
)


add_rule(
    rule_phone_cross_scheme,
    15,
    "Phone linked across households and schemes"
)


# ============================================================
# 5. BENEFIT / INCOME RULES
# ============================================================

print(
    "Applying financial rules..."
)


# ------------------------------------------------------------
# High benefit-to-income ratio
# ------------------------------------------------------------

benefit_ratio_threshold = (
    df["benefit_to_income_ratio"]
    .quantile(0.95)
)


rule_high_benefit_ratio = (
    df["benefit_to_income_ratio"]
    >=
    benefit_ratio_threshold
)


add_rule(
    rule_high_benefit_ratio,
    10,
    "Unusually high benefit relative to income"
)


# ------------------------------------------------------------
# High household benefit-to-income ratio
# ------------------------------------------------------------

household_ratio_threshold = (
    df["household_benefit_income_ratio"]
    .quantile(0.95)
)


rule_high_household_ratio = (
    df["household_benefit_income_ratio"]
    >=
    household_ratio_threshold
)


add_rule(
    rule_high_household_ratio,
    10,
    "High total household benefit relative to household income"
)


# ============================================================
# 6. REPEATED BENEFIT RULE
# ============================================================

previous_benefit_threshold = (
    df["previous_benefits_count"]
    .quantile(0.90)
)


rule_repeated_benefits = (
    df["previous_benefits_count"]
    >=
    previous_benefit_threshold
)


add_rule(
    rule_repeated_benefits,
    10,
    "High number of previous benefits"
)


# ============================================================
# 7. APPLICATION BURST RULE
# ============================================================

print(
    "Applying temporal rules..."
)


application_burst_threshold = (
    df["application_date_count"]
    .quantile(0.95)
)


rule_application_burst = (
    df["application_date_count"]
    >=
    application_burst_threshold
)


add_rule(
    rule_application_burst,
    8,
    "Unusually high application activity on same date"
)


# ============================================================
# 8. LONG PROCESSING DELAY
# ============================================================

approval_delay_threshold = (
    df["approval_delay_days"]
    .quantile(0.95)
)


rule_long_approval = (
    df["approval_delay_days"]
    >=
    approval_delay_threshold
)


add_rule(
    rule_long_approval,
    5,
    "Unusually long approval delay"
)


# ------------------------------------------------------------
# Payment delay
# ------------------------------------------------------------

payment_delay_threshold = (
    df["payment_delay_days"]
    .quantile(0.95)
)


rule_long_payment = (
    df["payment_delay_days"]
    >=
    payment_delay_threshold
)


add_rule(
    rule_long_payment,
    5,
    "Unusually long payment delay"
)


# ============================================================
# 9. HOUSEHOLD BENEFIT CONCENTRATION
# ============================================================

household_benefit_threshold = (
    df["household_benefit_total"]
    .quantile(0.95)
)


rule_high_household_benefit = (
    df["household_benefit_total"]
    >=
    household_benefit_threshold
)


add_rule(
    rule_high_household_benefit,
    5,
    "High total benefit concentration within household"
)


# ============================================================
# 10. CAP SCORE
# ============================================================

df["rule_risk_score"] = (
    df["rule_risk_score"]
    .clip(
        lower=0,
        upper=100
    )
    .round(2)
)


# ============================================================
# 11. RULE RISK LEVEL
# ============================================================

def classify_rule_risk(score):

    if score >= 60:
        return "HIGH"

    elif score >= 30:
        return "MEDIUM"

    elif score > 0:
        return "LOW"

    else:
        return "NORMAL"


df["rule_risk_level"] = (
    df["rule_risk_score"]
    .apply(classify_rule_risk)
)


# ============================================================
# 12. RULE TRIGGER COUNTS
# ============================================================

print("\n" + "=" * 70)
print("RULE TRIGGER COUNTS")
print("=" * 70)


rules = {

    "rule_shared_bank":
        rule_shared_bank,

    "rule_shared_phone":
        rule_shared_phone,

    "rule_bank_cross_scheme":
        rule_bank_cross_scheme,

    "rule_phone_cross_scheme":
        rule_phone_cross_scheme,

    "rule_high_benefit_ratio":
        rule_high_benefit_ratio,

    "rule_high_household_ratio":
        rule_high_household_ratio,

    "rule_repeated_benefits":
        rule_repeated_benefits,

    "rule_application_burst":
        rule_application_burst,

    "rule_long_approval":
        rule_long_approval,

    "rule_long_payment":
        rule_long_payment,

    "rule_high_household_benefit":
        rule_high_household_benefit
}


for name, mask in rules.items():

    print(
        f"{name:<35} "
        f"{mask.sum()} records"
    )


# ============================================================
# 13. SCORE DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("RULE RISK DISTRIBUTION")
print("=" * 70)


print(
    df["rule_risk_level"]
    .value_counts()
)


print("\nRule score statistics:")

print(
    df["rule_risk_score"]
    .describe()
)


# ============================================================
# 14. TOP RULE-BASED RISK
# ============================================================

print("\n" + "=" * 70)
print("TOP RULE-BASED RISK RECORDS")
print("=" * 70)


display_columns = [

    "beneficiary_id",

    "household_id",

    "scheme_name",

    "rule_count",

    "rule_risk_score",

    "rule_risk_level",

    "rule_reasons"
]


top_records = (
    df[display_columns]
    .sort_values(
        "rule_risk_score",
        ascending=False
    )
    .head(25)
)


print(
    top_records
    .to_string(index=False)
)


# ============================================================
# 15. SAVE
# ============================================================

df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# 16. COMPLETED
# ============================================================

print("\n" + "=" * 70)
print("RULE ENGINE V2 COMPLETED")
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