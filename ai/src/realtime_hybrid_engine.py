from ai.src.inference_engine import calculate_ml_risk


# ============================================================
# SCHEMEGUARD — REAL-TIME HYBRID RISK ENGINE
# GRAPH + RULES + ML
# ============================================================


# ============================================================
# GRAPH RISK
# ============================================================

def calculate_graph_risk(data):

    score = 0.0
    reasons = []

    shared_bank = data.get("shared_bank_count", 0)
    shared_phone = data.get("shared_phone_count", 0)
    shared_address = data.get("shared_address_count", 0)
    shared_house = data.get("shared_house_number_count", 0)

    cross_bank = data.get(
        "cross_scheme_bank_connections", 0
    )

    cross_phone = data.get(
        "cross_scheme_phone_connections", 0
    )

    cross_address = data.get(
        "cross_scheme_address_connections", 0
    )

    total_cross = data.get(
        "total_cross_scheme_connections", 0
    )

    multi_identifier = data.get(
        "multi_identifier_signal", 0
    )


    # --------------------------------------------------------
    # Shared identity signals
    # --------------------------------------------------------

    if shared_bank > 0:

        score += 25

        reasons.append(
            "Bank account shared across beneficiaries"
        )


    if shared_phone > 0:

        score += 25

        reasons.append(
            "Phone shared across beneficiaries"
        )


    if shared_address > 0:

        score += min(
            shared_address * 8,
            25
        )

        reasons.append(
            "Shared address relationship detected"
        )


    if shared_house > 0:

        score += min(
            shared_house * 4,
            15
        )

        reasons.append(
            "Shared house number relationship detected"
        )


    # --------------------------------------------------------
    # Cross-scheme relationships
    # --------------------------------------------------------

    if cross_bank > 0:

        score += 20

        reasons.append(
            "Bank account linked across schemes"
        )


    if cross_phone > 0:

        score += 20

        reasons.append(
            "Phone linked across schemes"
        )


    if cross_address > 0:

        score += min(
            cross_address * 5,
            20
        )

        reasons.append(
            "Address linked across schemes"
        )


    # --------------------------------------------------------
    # Overall relationship strength
    # --------------------------------------------------------

    if total_cross >= 3:

        score += 15

        reasons.append(
            "Strong cross-scheme relationship"
        )


    if multi_identifier >= 2:

        score += 20

        reasons.append(
            "Multiple identity relationship signals"
        )


    score = min(
        score,
        100
    )


    return round(score, 2), reasons


# ============================================================
# RULE RISK
# ============================================================

def calculate_rule_risk(data):

    score = 0.0
    reasons = []
    rule_count = 0


    # --------------------------------------------------------
    # Shared bank
    # --------------------------------------------------------

    if data.get("shared_bank_count", 0) > 0:

        score += 20
        rule_count += 1

        reasons.append(
            "Shared bank account detected"
        )


    # --------------------------------------------------------
    # Shared phone
    # --------------------------------------------------------

    if data.get("shared_phone_count", 0) > 0:

        score += 20
        rule_count += 1

        reasons.append(
            "Shared phone detected"
        )


    # --------------------------------------------------------
    # High benefit/income ratio
    # --------------------------------------------------------

    benefit_ratio = data.get(
        "benefit_to_income_ratio",
        0
    )

    if benefit_ratio >= 0.20:

        score += 15
        rule_count += 1

        reasons.append(
            "Unusually high benefit relative to income"
        )


    # --------------------------------------------------------
    # Household benefit/income ratio
    # --------------------------------------------------------

    household_ratio = data.get(
        "household_benefit_income_ratio",
        0
    )

    if household_ratio >= 0.20:

        score += 15
        rule_count += 1

        reasons.append(
            "High household benefit relative to income"
        )


    # --------------------------------------------------------
    # Repeated benefits
    # --------------------------------------------------------

    previous = data.get(
        "previous_benefits_count",
        0
    )

    if previous >= 10:

        score += 20
        rule_count += 1

        reasons.append(
            "High number of previous benefits"
        )


    # --------------------------------------------------------
    # Application burst
    # --------------------------------------------------------

    application_count = data.get(
        "application_date_count",
        1
    )

    if application_count >= 5:

        score += 15
        rule_count += 1

        reasons.append(
            "Unusually high application activity"
        )


    # --------------------------------------------------------
    # Approval delay
    # --------------------------------------------------------

    approval_delay = data.get(
        "approval_delay_days",
        0
    )

    if approval_delay >= 365:

        score += 10
        rule_count += 1

        reasons.append(
            "Unusually long approval delay"
        )


    # --------------------------------------------------------
    # Payment delay
    # --------------------------------------------------------

    payment_delay = data.get(
        "payment_delay_days",
        0
    )

    if payment_delay >= 365:

        score += 10
        rule_count += 1

        reasons.append(
            "Unusually long payment delay"
        )


    # --------------------------------------------------------
    # Household total benefit
    # --------------------------------------------------------

    household_benefit = data.get(
        "household_benefit_total",
        0
    )

    if household_benefit >= 100000:

        score += 15
        rule_count += 1

        reasons.append(
            "High total household benefit"
        )


    score = min(
        score,
        100
    )


    return round(score, 2), rule_count, reasons


# ============================================================
# HYBRID ENGINE
# ============================================================

def calculate_hybrid_risk(data):

    # --------------------------------------------------------
    # GRAPH
    # --------------------------------------------------------

    graph_score, graph_reasons = (
        calculate_graph_risk(data)
    )


    # --------------------------------------------------------
    # RULES
    # --------------------------------------------------------

    rule_score, rule_count, rule_reasons = (
        calculate_rule_risk(data)
    )


    # --------------------------------------------------------
    # ML
    # --------------------------------------------------------

    ml_result = calculate_ml_risk(data)

    ml_score = ml_result[
        "ml_risk_score"
    ]


    # --------------------------------------------------------
    # HYBRID SCORE
    #
    # Same overall philosophy as Hybrid V2:
    #
    # Graph = 35%
    # Rules = 30%
    # ML = 35%
    # --------------------------------------------------------

    hybrid_score = (
        graph_score * 0.35
        +
        rule_score * 0.30
        +
        ml_score * 0.35
    )


    hybrid_score = round(
        min(hybrid_score, 100),
        2
    )


    # --------------------------------------------------------
    # RISK LEVEL
    # --------------------------------------------------------

    if hybrid_score >= 70:

        risk_level = "HIGH"

    elif hybrid_score >= 40:

        risk_level = "MEDIUM"

    elif hybrid_score >= 15:

        risk_level = "LOW"

    else:

        risk_level = "NORMAL"


    # --------------------------------------------------------
    # AGREEMENT
    # --------------------------------------------------------

    layer_levels = []


    def level_from_score(score):

        if score >= 70:
            return "HIGH"

        elif score >= 40:
            return "MEDIUM"

        elif score >= 15:
            return "LOW"

        return "NORMAL"


    layer_levels.append(
        level_from_score(graph_score)
    )

    layer_levels.append(
        level_from_score(rule_score)
    )

    layer_levels.append(
        level_from_score(ml_score)
    )


    high_count = layer_levels.count(
        "HIGH"
    )

    medium_or_high = sum(
        level in ["HIGH", "MEDIUM"]
        for level in layer_levels
    )


    # --------------------------------------------------------
    # CONFIDENCE
    # --------------------------------------------------------

    if high_count >= 2:

        confidence = "HIGH"

        agreement_reason = (
            "Multiple AI layers independently "
            "indicate high risk"
        )

    elif medium_or_high >= 2:

        confidence = "MEDIUM"

        agreement_reason = (
            "Multiple AI layers provide "
            "supporting risk signals"
        )

    elif any(
        level in ["HIGH", "MEDIUM"]
        for level in layer_levels
    ):

        confidence = "LOW"

        agreement_reason = (
            "Risk signal detected by one "
            "primary layer"
        )

    else:

        confidence = "VERY_LOW"

        agreement_reason = (
            "No significant independent "
            "risk agreement"
        )


    # --------------------------------------------------------
    # COMBINE REASONS
    # --------------------------------------------------------

    reasons = []

    reasons.extend(
        graph_reasons
    )

    reasons.extend(
        rule_reasons
    )

    if ml_score >= 70:

        reasons.append(
            "Strong ML anomaly signal"
        )

    elif ml_score >= 40:

        reasons.append(
            "Moderate ML anomaly signal"
        )

    if ml_result[
        "ml_anomaly_prediction"
    ] == 1:

        if "ML anomaly signal detected" not in reasons:

            reasons.append(
                "ML anomaly signal detected"
            )


    reasons.append(
        agreement_reason
    )


    # Remove duplicate reasons

    reasons = list(
        dict.fromkeys(reasons)
    )


    # --------------------------------------------------------
    # STATUS
    # --------------------------------------------------------

    if risk_level == "HIGH":

        status = "REVIEW_REQUIRED"

    elif risk_level == "MEDIUM":

        status = "REVIEW_RECOMMENDED"

    elif risk_level == "LOW":

        status = "MONITOR"

    else:

        status = "NO_ACTION"


    return {

        "graph_risk_score":
            graph_score,

        "rule_risk_score":
            rule_score,

        "ml_risk_score":
            ml_score,

        "hybrid_risk_score":
            hybrid_score,

        "risk_level":
            risk_level,

        "detection_confidence":
            confidence,

        "status":
            status,

        "rule_count":
            rule_count,

        "ml_anomaly_prediction":
            ml_result[
                "ml_anomaly_prediction"
            ],

        "reasons":
            reasons
    }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print(
        "SCHEMEGUARD — REAL-TIME HYBRID ENGINE"
    )
    print("=" * 70)


    test_data = {

        "age": 42,

        "annual_income_inr":
            180000,

        "benefit_amount_inr":
            12000,

        "previous_benefits_count":
            2,

        "benefit_to_income_ratio":
            0.067,

        "approval_delay_days":
            30,

        "payment_delay_days":
            10,

        "total_processing_days":
            40,

        "household_beneficiary_count":
            2,

        "household_scheme_count":
            2,

        "household_bank_count":
            1,

        "household_phone_count":
            1,

        "household_address_count":
            2,

        "household_benefit_total":
            24000,

        "household_average_benefit":
            12000,

        "household_benefit_income_ratio":
            0.13,

        "shared_bank_count":
            0,

        "shared_phone_count":
            0,

        "shared_address_count":
            1,

        "shared_house_number_count":
            1,

        "cross_scheme_bank_connections":
            0,

        "cross_scheme_phone_connections":
            0,

        "cross_scheme_address_connections":
            1,

        "total_cross_scheme_connections":
            1,

        "multi_identifier_signal":
            0,

        "application_date_count":
            1,

        "household_application_date_count":
            1
    }


    result = calculate_hybrid_risk(
        test_data
    )


    print("\nGRAPH SCORE:")
    print(
        result["graph_risk_score"]
    )

    print("\nRULE SCORE:")
    print(
        result["rule_risk_score"]
    )

    print("\nML SCORE:")
    print(
        result["ml_risk_score"]
    )

    print("\nHYBRID SCORE:")
    print(
        result["hybrid_risk_score"]
    )

    print("\nRISK LEVEL:")
    print(
        result["risk_level"]
    )

    print("\nCONFIDENCE:")
    print(
        result["detection_confidence"]
    )

    print("\nSTATUS:")
    print(
        result["status"]
    )

    print("\nREASONS:")

    for reason in result["reasons"]:
        print(
            " -",
            reason
        )

    print(
        "\n✓ REAL-TIME HYBRID ENGINE READY"
    )