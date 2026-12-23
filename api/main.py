"""Account-opening fraud scoring API.

Scores one bank-account application and returns:
  - a calibrated fraud probability,
  - the expected loss in dollars (probability x credit limit x loss assumptions),
  - a recommended action (review / step_up / approve),
  - the top reasons that pushed the score up.

Model: class-weighted XGBoost on raw application fields plus three missing-value
flags, followed by Platt calibration. Thresholds and cost assumptions come from
serving_config.json, not from code.

Run locally:   uvicorn main:app --reload      then open /docs
"""
import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional, Union

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).parent))
sys.path.insert(0, str(MODEL_DIR))
sys.path.insert(0, str(Path(__file__).parent))
import features  # noqa: E402  (same module the model was trained with)

log = logging.getLogger("fraud_api")
logging.basicConfig(level=logging.INFO)

# Raw columns the model was trained on (month, device_fraud_count and the label are not inputs).
RAW_COLS = [
    "income", "name_email_similarity", "prev_address_months_count",
    "current_address_months_count", "customer_age", "days_since_request",
    "intended_balcon_amount", "payment_type", "zip_count_4w", "velocity_6h",
    "velocity_24h", "velocity_4w", "bank_branch_count_8w",
    "date_of_birth_distinct_emails_4w", "employment_status", "credit_risk_score",
    "email_is_free", "housing_status", "phone_home_valid", "phone_mobile_valid",
    "bank_months_count", "has_other_cards", "proposed_credit_limit", "foreign_request",
    "source", "session_length_in_minutes", "device_os", "keep_alive_session",
    "device_distinct_emails_8w",
]
CAT_COLS = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
# Fields that may be unknown. The dataset encodes "unknown" as a negative number.
OPTIONAL_COLS = [
    "prev_address_months_count", "current_address_months_count", "bank_months_count",
    "intended_balcon_amount", "session_length_in_minutes", "device_distinct_emails_8w",
]
MISSING_SENTINEL = -1.0
N_REASONS = 3


# ---------------------------------------------------------------- scoring core
class Bundle:
    """Everything loaded at startup."""

    def __init__(self, model_dir: Path):
        self.cfg = json.loads((model_dir / "serving_config.json").read_text())
        self.model = joblib.load(model_dir / self.cfg["model_file"])
        self.calibrator = joblib.load(model_dir / self.cfg["calibrator_file"])
        self.pre = self.model.named_steps["pre"]
        self.booster = self.model.named_steps["clf"].get_booster()
        self.feature_names = [n.split("__", 1)[1] for n in self.pre.get_feature_names_out()]
        self._check_versions()

    def _check_versions(self):
        import sklearn
        expected = self.cfg.get("library_versions", {})
        actual = {"scikit-learn": sklearn.__version__, "xgboost": xgb.__version__}
        for lib, ver in expected.items():
            if lib in actual and actual[lib] != ver:
                log.warning("Version mismatch for %s: model saved with %s, running %s",
                            lib, ver, actual[lib])


def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def prepare(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Raw application rows -> model input (unknown values become -1, then flagged)."""
    X = df_raw[RAW_COLS].copy()
    for c in OPTIONAL_COLS:
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(MISSING_SENTINEL)
    return features.add_missing_flags(X)


def score_frame(df_raw: pd.DataFrame, bundle: Optional["Bundle"] = None) -> pd.DataFrame:
    """Score a DataFrame of raw applications. Used by the API and by the parity test."""
    b = bundle or BUNDLE
    X = prepare(df_raw)
    raw = b.model.predict_proba(X)[:, 1]
    p = b.calibrator.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]
    cfg = b.cfg
    limit = df_raw["proposed_credit_limit"].to_numpy(dtype=float)
    expected_loss = p * limit * cfg["loss_fraction"] * cfg["stop_rate"]
    action = np.where(
        expected_loss >= cfg["expected_loss_capacity_threshold_usd"], "review",
        np.where(expected_loss > cfg["review_cost_usd"], "step_up", "approve"),
    )
    return pd.DataFrame({
        "raw_score": raw, "fraud_probability": p,
        "expected_loss_usd": expected_loss, "action": action,
    }, index=df_raw.index)


def reason_codes(X: pd.DataFrame, b: "Bundle", n: int = N_REASONS) -> list:
    """Top features that increased the score for ONE application (XGBoost native contributions).

    Contributions are on the model's class-weighted log-odds scale. Use them to rank
    reasons relative to each other, not as probabilities.
    """
    Xt = b.pre.transform(X)
    contribs = b.booster.predict(xgb.DMatrix(Xt), pred_contribs=True)[0][:-1]  # last = bias
    order = np.argsort(-contribs)[:n]
    out = []
    for j in order:
        if contribs[j] <= 0:
            break
        name = b.feature_names[j]
        feature, value = name, None
        for cat in CAT_COLS:
            if name.startswith(cat + "_"):
                feature, value = cat, name[len(cat) + 1:]
                break
        else:
            if name.endswith("_missing"):
                value = "unknown"
            elif name in X.columns:
                v = X.iloc[0][name]
                value = None if pd.isna(v) else float(v)
        out.append({"feature": feature, "input_value": value, "contribution": round(float(contribs[j]), 3)})
    return out


BUNDLE: Optional[Bundle] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global BUNDLE
    try:
        BUNDLE = Bundle(MODEL_DIR)
        log.info("Loaded model %s", BUNDLE.cfg["model_version"])
    except Exception:  # keep the app up so /health can report the problem
        log.exception("Model failed to load from %s", MODEL_DIR)
        BUNDLE = None
    yield


app = FastAPI(
    title="Account-Opening Fraud Scoring API",
    description="Calibrated fraud probability, expected loss, recommended action and reason codes "
                "for a bank-account application.",
    version="2.0.0",
    lifespan=lifespan,
)


# -------------------------------------------------------------------- schemas
Binary = Literal[0, 1]


class Application(BaseModel):
    """One account application. Optional fields may be null when unknown."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "income": 0.6, "name_email_similarity": 0.49, "prev_address_months_count": None,
        "current_address_months_count": 52, "customer_age": 30, "days_since_request": 0.015,
        "intended_balcon_amount": None, "payment_type": "AB", "zip_count_4w": 1264,
        "velocity_6h": 5300.0, "velocity_24h": 4746.0, "velocity_4w": 4910.0,
        "bank_branch_count_8w": 9, "date_of_birth_distinct_emails_4w": 9,
        "employment_status": "CA", "credit_risk_score": 122, "email_is_free": 1,
        "housing_status": "BA", "phone_home_valid": 0, "phone_mobile_valid": 1,
        "bank_months_count": 5, "has_other_cards": 0, "proposed_credit_limit": 200.0,
        "foreign_request": 0, "source": "INTERNET", "session_length_in_minutes": 5.08,
        "device_os": "windows", "keep_alive_session": 1, "device_distinct_emails_8w": 1,
    }})

    income: float = Field(ge=0, le=1, description="Normalized income, 0 to 1")
    name_email_similarity: float = Field(ge=0, le=1)
    prev_address_months_count: Optional[int] = Field(None, ge=0, le=600)
    current_address_months_count: Optional[int] = Field(None, ge=0, le=600)
    customer_age: int = Field(ge=10, le=100, description="Age (the dataset stores decade bins)")
    days_since_request: float = Field(ge=0, le=100)
    intended_balcon_amount: Optional[float] = Field(None, ge=0, le=1000)
    payment_type: Literal["AA", "AB", "AC", "AD", "AE"]
    zip_count_4w: int = Field(ge=0, le=100000)
    velocity_6h: float = Field(ge=0, le=100000)
    velocity_24h: float = Field(ge=0, le=100000)
    velocity_4w: float = Field(ge=0, le=100000)
    bank_branch_count_8w: int = Field(ge=0, le=10000)
    date_of_birth_distinct_emails_4w: int = Field(ge=0, le=100)
    employment_status: Literal["CA", "CB", "CC", "CD", "CE", "CF", "CG"]
    credit_risk_score: int = Field(ge=-300, le=600)
    email_is_free: Binary
    housing_status: Literal["BA", "BB", "BC", "BD", "BE", "BF", "BG"]
    phone_home_valid: Binary
    phone_mobile_valid: Binary
    bank_months_count: Optional[int] = Field(None, ge=0, le=600)
    has_other_cards: Binary
    proposed_credit_limit: float = Field(gt=0, le=5000)
    foreign_request: Binary
    source: Literal["INTERNET", "TELEAPP"]
    session_length_in_minutes: Optional[float] = Field(None, ge=0, le=1000)
    device_os: Literal["windows", "linux", "macintosh", "x11", "other"]
    keep_alive_session: Binary
    device_distinct_emails_8w: Optional[int] = Field(None, ge=0, le=20)


class ReasonCode(BaseModel):
    feature: str
    input_value: Union[float, str, None] = None
    contribution: float


class ScoreOut(BaseModel):
    model_version: str
    fraud_probability: float = Field(description="Calibrated probability of fraud")
    expected_loss_usd: float = Field(description="probability x credit limit x loss assumptions")
    action: Literal["review", "step_up", "approve"]
    reason_codes: list[ReasonCode]
    raw_score: float = Field(description="Uncalibrated model score, for debugging")


# ------------------------------------------------------------------ endpoints
@app.get("/health")
def health():
    return {
        "status": "ok" if BUNDLE else "model_not_loaded",
        "model_version": BUNDLE.cfg["model_version"] if BUNDLE else None,
    }


@app.get("/model-info")
def model_info():
    if BUNDLE is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    keys = ["model_version", "trained_on", "calibrated_on", "review_cost_usd", "loss_fraction",
            "stop_rate", "expected_loss_capacity_threshold_usd", "capacity_alerts_per_month",
            "notes"]
    return {k: BUNDLE.cfg.get(k) for k in keys}


@app.post("/score", response_model=ScoreOut)
@app.post("/predict", response_model=ScoreOut, include_in_schema=False)  # old route name
def score(application: Application):
    if BUNDLE is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    row = pd.DataFrame([application.model_dump()])
    res = score_frame(row).iloc[0]
    return ScoreOut(
        model_version=BUNDLE.cfg["model_version"],
        fraud_probability=round(float(res["fraud_probability"]), 5),
        expected_loss_usd=round(float(res["expected_loss_usd"]), 2),
        action=res["action"],
        reason_codes=reason_codes(prepare(row), BUNDLE),
        raw_score=round(float(res["raw_score"]), 5),
    )
