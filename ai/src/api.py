from fastapi import FastAPI, HTTPException
from pathlib import Path
from typing import Optional
import pandas as pd
import uvicorn

from pydantic import BaseModel, Field
from ai.src.inference_engine import calculate_ml_risk
from ai.src.realtime_hybrid_engine import calculate_hybrid_risk
# ============================================================
# SCHEMEGUARD — AI API
# ============================================================

BASE_PATH = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_PATH
    / "data"
    / "v2"
    / "SchemeGuard_Hybrid_V2.csv"
)


# ============================================================
# FASTAPI APPLICATION
# ============================================================
# ============================================================
# DYNAMIC BENEFICIARY REQUEST
# ============================================================

class BeneficiaryRequest(BaseModel):

    beneficiary_id: str

    age: int = Field(ge=0, le=120)

    annual_income_inr: float = Field(ge=0)

    benefit_amount_inr: float = Field(ge=0)

    previous_benefits_count: int = Field(ge=0)

    scheme_name: str

    household_id: Optional[str] = None

    household_beneficiary_count: int = Field(
        default=1,
        ge=1
    )

    household_scheme_count: int = Field(
        default=1,
        ge=1
    )

    household_bank_count: int = Field(
        default=1,
        ge=1
    )

    household_phone_count: int = Field(
        default=1,
        ge=1
    )

    household_address_count: int = Field(
        default=1,
        ge=1
    )

    household_benefit_total: float = Field(
        default=0,
        ge=0
    )

    household_average_benefit: float = Field(
        default=0,
        ge=0
    )

    household_benefit_income_ratio: float = Field(
        default=0,
        ge=0
    )

    shared_bank_count: int = Field(
        default=0,
        ge=0
    )

    shared_phone_count: int = Field(
        default=0,
        ge=0
    )

    shared_address_count: int = Field(
        default=0,
        ge=0
    )

    shared_house_number_count: int = Field(
        default=0,
        ge=0
    )

    cross_scheme_bank_connections: int = Field(
        default=0,
        ge=0
    )

    cross_scheme_phone_connections: int = Field(
        default=0,
        ge=0
    )

    cross_scheme_address_connections: int = Field(
        default=0,
        ge=0
    )

    total_cross_scheme_connections: int = Field(
        default=0,
        ge=0
    )

    multi_identifier_signal: int = Field(
        default=0,
        ge=0
    )

    application_date_count: int = Field(
        default=1,
        ge=1
    )

    household_application_date_count: int = Field(
        default=1,
        ge=1
    )

    approval_delay_days: float = Field(
        default=0,
        ge=0
    )

    payment_delay_days: float = Field(
        default=0,
        ge=0
    )

    total_processing_days: float = Field(
        default=0,
        ge=0
    )

    benefit_to_income_ratio: float = Field(
        default=0,
        ge=0
    )
app = FastAPI(
    title="SchemeGuard AI API",
    description=(
        "AI risk analysis API for SchemeGuard. "
        "Combines graph analysis, rule-based detection "
        "and machine-learning anomaly detection."
    ),
    version="2.0.0"
)


# ============================================================
# LOAD AI RESULTS
# ============================================================

if not DATA_PATH.exists():

    raise RuntimeError(
        f"SchemeGuard AI dataset not found:\n{DATA_PATH}"
    )


df = pd.read_csv(DATA_PATH)

df["beneficiary_id"] = (
    df["beneficiary_id"]
    .astype(str)
)


# ============================================================
# HELPER — CLEAN VALUES
# ============================================================

def clean_value(value):

    if pd.isna(value):
        return None

    # Convert numpy numeric types to Python types
    if hasattr(value, "item"):

        try:
            return value.item()

        except Exception:
            pass

    return value


# ============================================================
# BUILD RESPONSE
# ============================================================

def build_analysis(row):

    reasons = []

    if isinstance(
        row.get("risk_reasons"),
        str
    ):

        reasons = [
            reason.strip()
            for reason in row["risk_reasons"].split("|")
            if reason.strip()
        ]


    return {

        "beneficiary_id":
            clean_value(
                row["beneficiary_id"]
            ),

        "risk_score":
            round(
                float(
                    row["hybrid_risk_score"]
                ),
                2
            ),

        "risk_level":
            clean_value(
                row["risk_level"]
            ),

        "confidence":
            clean_value(
                row["detection_confidence"]
            ),

        "signals": {

            "graph": round(
                float(
                    row["graph_risk_score"]
                ),
                2
            ),

            "rules": round(
                float(
                    row["rule_risk_score"]
                ),
                2
            ),

            "ml": round(
                float(
                    row["ml_risk_score"]
                ),
                2
            )
        },

        "graph_analysis": {

            "suspicious_identifier_count":
                int(
                    row[
                        "suspicious_identifier_count"
                    ]
                ),

            "multiple_suspicious_identifiers":
                bool(
                    row[
                        "multiple_suspicious_identifiers"
                    ]
                ),

            "bank_cross_household":
                bool(
                    row[
                        "bank_cross_household"
                    ]
                ),

            "phone_cross_household":
                bool(
                    row[
                        "phone_cross_household"
                    ]
                )
        },

        "rules": {

            "rule_count":
                int(
                    row["rule_count"]
                )
        },

        "ml": {

            "anomaly_detected":
                bool(
                    row[
                        "ml_anomaly_prediction"
                    ]
                )
        },

        "reasons":
            reasons,

        "status":
            (
                "REVIEW_REQUIRED"
                if row["risk_level"]
                in ["HIGH", "MEDIUM"]
                else "NO_ACTION"
            )
    }


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():

    return {

        "service":
            "SchemeGuard AI",

        "version":
            "2.0.0",

        "status":
            "online",

        "records_loaded":
            len(df),

        "endpoints": [

            "/health",

            "/analyze/{beneficiary_id}",

            "/high-risk",

            "/statistics"
        ]
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    return {

        "status":
            "healthy",

        "service":
            "SchemeGuard AI",

        "records_loaded":
            len(df)
    }


# ============================================================
# ANALYZE BENEFICIARY
# ============================================================

@app.get(
    "/analyze/{beneficiary_id}"
)
def analyze_beneficiary(
    beneficiary_id: str
):

    matches = df[
        df["beneficiary_id"]
        ==
        beneficiary_id
    ]


    if matches.empty:

        raise HTTPException(
            status_code=404,
            detail=(
                f"Beneficiary "
                f"{beneficiary_id} "
                f"not found."
            )
        )


    row = matches.iloc[0]

    return build_analysis(row)

# ============================================================
# DYNAMIC ANALYSIS ENDPOINT
# ============================================================

@app.post("/analyze")
def analyze_dynamic(request: BeneficiaryRequest):

    data = request.model_dump()

    result = calculate_hybrid_risk(data)

    return {

        "beneficiary_id":
            request.beneficiary_id,

        "analysis_mode":
            "real_time_hybrid",

        "risk_score":
            result["hybrid_risk_score"],

        "risk_level":
            result["risk_level"],

        "confidence":
            result["detection_confidence"],

        "status":
            result["status"],

        "signals": {

            "graph":
                result["graph_risk_score"],

            "rules":
                result["rule_risk_score"],

            "ml":
                result["ml_risk_score"]
        },

        "graph": {

            "risk_score":
                result["graph_risk_score"]
        },

        "rules": {

            "risk_score":
                result["rule_risk_score"],

            "rule_count":
                result["rule_count"]
        },

        "ml": {

            "risk_score":
                result["ml_risk_score"],

            "anomaly_detected":
                bool(
                    result[
                        "ml_anomaly_prediction"
                    ]
                )
        },

        "reasons":
            result["reasons"]
    }
# ============================================================
# HIGH-RISK BENEFICIARIES
# ============================================================

@app.get("/high-risk")
def high_risk(
    limit: int = 20
):

    if limit < 1:

        raise HTTPException(
            status_code=400,
            detail="limit must be greater than 0"
        )


    results = (
        df[
            df["risk_level"]
            ==
            "HIGH"
        ]
        .sort_values(
            "hybrid_risk_score",
            ascending=False
        )
        .head(limit)
    )


    response = []

    for _, row in results.iterrows():

        response.append(
            build_analysis(row)
        )


    return {

        "count":
            len(response),

        "results":
            response
    }


# ============================================================
# STATISTICS
# ============================================================

@app.get("/statistics")
def statistics():

    risk_distribution = (
        df["risk_level"]
        .value_counts()
        .to_dict()
    )


    confidence_distribution = (
        df["detection_confidence"]
        .value_counts()
        .to_dict()
    )


    return {

        "total_records":
            len(df),

        "risk_distribution":
            risk_distribution,

        "confidence_distribution":
            confidence_distribution,

        "average_risk_score":
            round(
                float(
                    df[
                        "hybrid_risk_score"
                    ].mean()
                ),
                2
            ),

        "high_risk_count":
            int(
                (
                    df["risk_level"]
                    ==
                    "HIGH"
                ).sum()
            ),

        "medium_risk_count":
            int(
                (
                    df["risk_level"]
                    ==
                    "MEDIUM"
                ).sum()
            ),

        "low_risk_count":
            int(
                (
                    df["risk_level"]
                    ==
                    "LOW"
                ).sum()
            ),

        "normal_count":
            int(
                (
                    df["risk_level"]
                    ==
                    "NORMAL"
                ).sum()
            )
    }


# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":

    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )