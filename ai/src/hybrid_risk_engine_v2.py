import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# SCHEMEGUARD — HYBRID RISK ENGINE V2
# GRAPH + RULES + ML
# ============================================================

BASE_PATH = Path(__file__).resolve().parent.parent

GRAPH_PATH = (
    BASE_PATH
    / "data"
    / "v2"
    / "SchemeGuard_Graph_V3.csv"
)

RULE_PATH = (
    BASE_PATH
    / "data"
    / "v2"
    / "SchemeGuard_Rules_V2.csv"
)

ML_PATH = (
    BASE_PATH
    / "data"
    / "v2"
    / "SchemeGuard_ML_V2.csv"
)

OUTPUT_PATH = (
    BASE_PATH
    / "data"
    / "v2"
    / "SchemeGuard_Hybrid_V2.csv"
)


print("=" * 70)
print("SCHEMEGUARD — HYBRID RISK ENGINE V2")
print("GRAPH + RULES + ML")
print("=" * 70)


# ============================================================
# 1. LOAD DATA
# ============================================================

for path in [
    GRAPH_PATH,
    RULE_PATH,
    ML_PATH
]:

    if not path.exists():

        raise FileNotFoundError(
            f"\nRequired file not found:\n{path}"
        )


print("\nLoading Graph V3...")
graph_df = pd.read_csv(GRAPH_PATH)

print("Loading Rules V2...")
rule_df = pd.read_csv(RULE_PATH)

print("Loading ML V2...")
ml_df = pd.read_csv(ML_PATH)


print("\nDataset sizes:")

print(
    f"Graph : {len(graph_df)}"
)

print(
    f"Rules : {len(rule_df)}"
)

print(
    f"ML    : {len(ml_df)}"
)


# ============================================================
# 2. VERIFY BENEFICIARY IDs
# ============================================================

print("\n" + "=" * 70)
print("DATA ALIGNMENT")
print("=" * 70)


graph_ids = set(
    graph_df["beneficiary_id"]
)

rule_ids = set(
    rule_df["beneficiary_id"]
)

ml_ids = set(
    ml_df["beneficiary_id"]
)


if graph_ids != rule_ids:

    raise ValueError(
        "Graph and Rule beneficiary IDs do not match."
    )


if graph_ids != ml_ids:

    raise ValueError(
        "Graph and ML beneficiary IDs do not match."
    )


print(
    "✓ All three datasets contain matching beneficiaries."
)


# ============================================================
# 3. SELECT REQUIRED COLUMNS
# ============================================================

graph_columns = [

    "beneficiary_id",

    "graph_risk_score",

    "graph_risk_level",

    "graph_risk_reasons",

    "suspicious_identifier_count",

    "multiple_suspicious_identifiers",

    "bank_cross_household",

    "phone_cross_household",

    "bank_cross_scheme",

    "phone_cross_scheme"
]


rule_columns = [

    "beneficiary_id",

    "rule_risk_score",

    "rule_risk_level",

    "rule_reasons",

    "rule_count"
]


ml_columns = [

    "beneficiary_id",

    "ml_risk_score",

    "ml_risk_level",

    "ml_anomaly_prediction"
]


graph = graph_df[
    graph_columns
].copy()


rules = rule_df[
    rule_columns
].copy()


ml = ml_df[
    ml_columns
].copy()


# ============================================================
# 4. MERGE
# ============================================================

print("\nMerging risk layers...")


df = graph.merge(
    rules,
    on="beneficiary_id",
    how="inner"
)


df = df.merge(
    ml,
    on="beneficiary_id",
    how="inner"
)


print(
    f"Merged records: {len(df)}"
)


if len(df) != len(graph_df):

    raise ValueError(
        "Some beneficiary records were lost during merge."
    )


# ============================================================
# 5. CLEAN SCORES
# ============================================================

score_columns = [

    "graph_risk_score",

    "rule_risk_score",

    "ml_risk_score"
]


for column in score_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    ).fillna(0)


# ============================================================
# 6. BASE HYBRID SCORE
# ============================================================

print("\nCalculating hybrid score...")


# ML receives the largest weight because it captures
# broader statistical anomalies.
#
# Graph and Rules provide explainable relationship evidence.

GRAPH_WEIGHT = 0.30

RULE_WEIGHT = 0.30

ML_WEIGHT = 0.40


df["base_hybrid_score"] = (

    df["graph_risk_score"]
    * GRAPH_WEIGHT

    +

    df["rule_risk_score"]
    * RULE_WEIGHT

    +

    df["ml_risk_score"]
    * ML_WEIGHT

)


# ============================================================
# 7. STRONG GRAPH OVERRIDE
# ============================================================

# A strong cross-household bank/phone relationship
# should not be diluted too heavily by a low ML score.

strong_graph_signal = (

    (
        df["bank_cross_household"] > 0
    )

    |

    (
        df["phone_cross_household"] > 0
    )

)


df["strong_graph_signal"] = (
    strong_graph_signal.astype(int)
)


# If graph detects a strong cross-household identity
# relationship, ensure the final score reflects it.

df["hybrid_score_after_graph"] = (
    df["base_hybrid_score"]
)


graph_override_mask = (
    strong_graph_signal
    &
    (
        df["base_hybrid_score"] < 60
    )
)


df.loc[
    graph_override_mask,
    "hybrid_score_after_graph"
] = (
    df.loc[
        graph_override_mask,
        "base_hybrid_score"
    ]
    +
    15
)


# ============================================================
# 8. MULTI-LAYER AGREEMENT BONUS
# ============================================================

# When Graph + Rules + ML all independently indicate
# elevated risk, increase confidence.

all_elevated = (

    (
        df["graph_risk_score"] >= 40
    )

    &

    (
        df["rule_risk_score"] >= 30
    )

    &

    (
        df["ml_risk_score"] >= 40
    )

)


df["multi_layer_agreement"] = (
    all_elevated.astype(int)
)


df.loc[
    all_elevated,
    "hybrid_score_after_graph"
] += 10


# ============================================================
# 9. GRAPH + RULE AGREEMENT
# ============================================================

graph_rule_agreement = (

    (
        df["graph_risk_score"] >= 40
    )

    &

    (
        df["rule_risk_score"] >= 30
    )

)


df["graph_rule_agreement"] = (
    graph_rule_agreement.astype(int)
)


df.loc[
    graph_rule_agreement,
    "hybrid_score_after_graph"
] += 5


# ============================================================
# 10. CAP FINAL SCORE
# ============================================================

df["hybrid_risk_score"] = (
    df["hybrid_score_after_graph"]
    .clip(
        lower=0,
        upper=100
    )
    .round(2)
)


# ============================================================
# 11. FINAL RISK LEVEL
# ============================================================

def classify_final_risk(score):

    if score >= 70:

        return "HIGH"

    elif score >= 40:

        return "MEDIUM"

    elif score >= 15:

        return "LOW"

    else:

        return "NORMAL"


df["risk_level"] = (
    df["hybrid_risk_score"]
    .apply(classify_final_risk)
)


# ============================================================
# 12. FINAL RISK REASONS
# ============================================================

def generate_final_reasons(row):

    reasons = []


    # --------------------------------------------------------
    # Graph evidence
    # --------------------------------------------------------

    if row["graph_risk_score"] >= 70:

        reasons.append(
            "Strong graph relationship anomaly"
        )

    elif row["graph_risk_score"] >= 40:

        reasons.append(
            "Moderate graph relationship anomaly"
        )


    # --------------------------------------------------------
    # Rules evidence
    # --------------------------------------------------------

    if row["rule_risk_score"] >= 60:

        reasons.append(
            "Multiple rule violations detected"
        )

    elif row["rule_risk_score"] >= 30:

        reasons.append(
            "Multiple rule-based warning signals"
        )

    elif row["rule_risk_score"] > 0:

        reasons.append(
            "Rule-based warning signal"
        )


    # --------------------------------------------------------
    # ML evidence
    # --------------------------------------------------------

    if row["ml_risk_score"] >= 70:

        reasons.append(
            "Strong ML anomaly signal"
        )

    elif row["ml_risk_score"] >= 40:

        reasons.append(
            "Moderate ML anomaly signal"
        )


    # --------------------------------------------------------
    # Specific identity evidence
    # --------------------------------------------------------

    if row["bank_cross_household"] > 0:

        reasons.append(
            "Bank account linked across households"
        )


    if row["phone_cross_household"] > 0:

        reasons.append(
            "Phone linked across households"
        )


    # --------------------------------------------------------
    # Agreement
    # --------------------------------------------------------

    if row["multi_layer_agreement"]:

        reasons.append(
            "Graph, rules and ML independently agree"
        )


    if not reasons:

        return (
            "No significant anomaly detected"
        )


    return " | ".join(
        dict.fromkeys(reasons)
    )


df["risk_reasons"] = (
    df.apply(
        generate_final_reasons,
        axis=1
    )
)


# ============================================================
# 13. CONFIDENCE
# ============================================================

# Confidence represents agreement between the three
# independent layers, NOT probability of fraud.

def calculate_confidence(row):

    elevated_layers = 0


    if row["graph_risk_score"] >= 40:

        elevated_layers += 1


    if row["rule_risk_score"] >= 30:

        elevated_layers += 1


    if row["ml_risk_score"] >= 40:

        elevated_layers += 1


    if elevated_layers == 3:

        return "HIGH"


    elif elevated_layers == 2:

        return "MEDIUM"


    elif elevated_layers == 1:

        return "LOW"


    return "VERY_LOW"


df["detection_confidence"] = (
    df.apply(
        calculate_confidence,
        axis=1
    )
)


# ============================================================
# 14. RISK DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("FINAL RISK DISTRIBUTION")
print("=" * 70)


print(
    df["risk_level"]
    .value_counts()
)


# ============================================================
# 15. CONFIDENCE DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("DETECTION CONFIDENCE")
print("=" * 70)


print(
    df["detection_confidence"]
    .value_counts()
)


# ============================================================
# 16. LAYER COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("RISK LAYER COMPARISON")
print("=" * 70)


print(
    "\nGraph:"
)

print(
    df["graph_risk_level"]
    .value_counts()
)


print(
    "\nRules:"
)

print(
    df["rule_risk_level"]
    .value_counts()
)


print(
    "\nML:"
)

print(
    df["ml_risk_level"]
    .value_counts()
)


print(
    "\nHybrid:"
)

print(
    df["risk_level"]
    .value_counts()
)


# ============================================================
# 17. TOP FINAL RISKS
# ============================================================

print("\n" + "=" * 70)
print("TOP SCHEMEGUARD RISKS")
print("=" * 70)


display_columns = [

    "beneficiary_id",

    "graph_risk_score",

    "rule_risk_score",

    "ml_risk_score",

    "hybrid_risk_score",

    "risk_level",

    "detection_confidence",

    "risk_reasons"
]


top_records = (
    df[display_columns]
    .sort_values(
        "hybrid_risk_score",
        ascending=False
    )
    .head(25)
)


print(
    top_records
    .to_string(index=False)
)


# ============================================================
# 18. HIGH-RISK RECORDS
# ============================================================

print("\n" + "=" * 70)
print("HIGH-RISK RECORD COUNT")
print("=" * 70)


high_count = (
    df["risk_level"] == "HIGH"
).sum()


medium_count = (
    df["risk_level"] == "MEDIUM"
).sum()


print(
    f"HIGH   : {high_count}"
)

print(
    f"MEDIUM : {medium_count}"
)


# ============================================================
# 19. SAVE
# ============================================================

df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# 20. COMPLETED
# ============================================================

print("\n" + "=" * 70)
print("HYBRID RISK ENGINE V2 COMPLETED")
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