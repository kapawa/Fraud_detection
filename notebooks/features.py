import numpy as np
import pandas as pd

FLAG_COLS  = ["intended_balcon_amount", "prev_address_months_count", "bank_months_count"]
NAN_ONLY   = ["current_address_months_count", "session_length_in_minutes", "device_distinct_emails_8w"]
DROP_COLS  = ["fraud_bool", "month", "device_fraud_count"]
VEL_COLS   = ["vel_6h_to_24h", "vel_24h_to_4w", "vel_6h_to_4w"]
RATIO_COLS = VEL_COLS + ["limit_to_income", "bal_to_limit", "addr_stability", "zip_to_branch_ratio_4w"]  # non-negative -> log1p for LR
OTHER_NEW  = ["log_days_since_request", "n_missing", "valid_contacts", "high_similarity_email"]

def add_missing_flags(df):
    out = df.copy()
    for c in FLAG_COLS + NAN_ONLY:
        out[c] = out[c].astype("float32")
    for c in FLAG_COLS:
        out[f"{c}_missing"] = (out[c].lt(0) | out[c].isna()).astype("int8")   # idempotent
    for c in FLAG_COLS + NAN_ONLY:
        out.loc[out[c] < 0, c] = np.nan
    return out

def add_features(df, q_sim):
    out = df.copy()
    eps = 1e-6
    arith = ["customer_age", "zip_count_4w", "bank_branch_count_8w", "phone_home_valid", "phone_mobile_valid"]
    out[arith] = out[arith].astype("float32")          # downcast ints overflow silently
    v6, v24, v4w = (out[c].clip(lower=0) for c in ["velocity_6h", "velocity_24h", "velocity_4w"])
    out["vel_6h_to_24h"] = v6 / (v24 + eps)
    out["vel_24h_to_4w"] = v24 / (v4w + eps)
    out["vel_6h_to_4w"]  = v6 / (v4w + eps)
    out["limit_to_income"] = out["proposed_credit_limit"] / (out["income"] + eps)
    out["bal_to_limit"]    = out["intended_balcon_amount"] / (out["proposed_credit_limit"] + eps)
    out["addr_stability"]  = out["current_address_months_count"] / (out["customer_age"] * 12 + eps)
    out["zip_to_branch_ratio_4w"] = out["zip_count_4w"] / (out["bank_branch_count_8w"] + 1)
    out["log_days_since_request"] = np.log1p(out["days_since_request"].clip(lower=0))
    out["n_missing"] = out[[f"{c}_missing" for c in FLAG_COLS]].sum(axis=1)
    out["valid_contacts"] = out["phone_home_valid"] + out["phone_mobile_valid"]
    out["high_similarity_email"] = (out["name_email_similarity"] >= q_sim).astype("int8")
    return out.replace([np.inf, -np.inf], np.nan)

def prepare(raw, q_sim):
    """Raw application row(s) -> model-ready features (the API calls this)."""
    return add_features(add_missing_flags(raw), q_sim)
