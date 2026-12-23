"""API tests. Run:  MODEL_DIR=/path/to/model/files pytest -q test_api.py"""
import os

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import main

EXAMPLE = main.Application.model_config["json_schema_extra"]["example"]


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:
        assert main.BUNDLE is not None, "model failed to load; check MODEL_DIR"
        yield c


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["model_version"]


def test_score_example(client):
    r = client.post("/score", json=EXAMPLE)
    assert r.status_code == 200, r.text
    b = r.json()
    assert 0 <= b["fraud_probability"] <= 1
    assert b["action"] in {"review", "step_up", "approve"}
    assert b["expected_loss_usd"] == pytest.approx(
        b["fraud_probability"] * EXAMPLE["proposed_credit_limit"]
        * main.BUNDLE.cfg["loss_fraction"] * main.BUNDLE.cfg["stop_rate"], abs=0.02)
    assert len(b["reason_codes"]) <= main.N_REASONS
    assert all(rc["contribution"] > 0 for rc in b["reason_codes"])


def test_unknown_fields_scored_as_missing(client):
    unknown = dict(EXAMPLE, prev_address_months_count=None, bank_months_count=None,
                   intended_balcon_amount=None)
    known = dict(EXAMPLE, prev_address_months_count=40, bank_months_count=12,
                 intended_balcon_amount=5.0)
    p_unknown = client.post("/score", json=unknown).json()["raw_score"]
    p_known = client.post("/score", json=known).json()["raw_score"]
    assert p_unknown != p_known   # missingness changes the score


def test_old_route_still_works(client):
    assert client.post("/predict", json=EXAMPLE).status_code == 200


@pytest.mark.parametrize("field,value", [
    ("payment_type", "ZZ"), ("housing_status", "BX"), ("device_os", "beos"),
    ("income", 1.5), ("customer_age", 5), ("proposed_credit_limit", 0),
    ("proposed_credit_limit", 99999), ("email_is_free", 2), ("velocity_6h", -5),
])
def test_invalid_input_rejected(client, field, value):
    assert client.post("/score", json=dict(EXAMPLE, **{field: value})).status_code == 422


def test_extra_and_missing_fields_rejected(client):
    assert client.post("/score", json=dict(EXAMPLE, month=3)).status_code == 422
    bad = {k: v for k, v in EXAMPLE.items() if k != "income"}
    assert client.post("/score", json=bad).status_code == 422


def test_batch_scoring_matches_single(client):
    rows = pd.DataFrame([EXAMPLE, dict(EXAMPLE, proposed_credit_limit=1500.0, housing_status="BB")])
    batch = main.score_frame(rows)
    for i in range(2):
        single = client.post("/score", json=rows.iloc[i].where(rows.iloc[i].notna(), None).to_dict()).json()
        assert single["fraud_probability"] == pytest.approx(batch["fraud_probability"].iloc[i], abs=1e-5)


# Keep last: it unloads the global model.
def test_model_not_loaded_returns_503(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MODEL_DIR", tmp_path)
    with TestClient(main.app) as c:
        assert c.get("/health").json()["status"] == "model_not_loaded"
        assert c.post("/score", json=EXAMPLE).status_code == 503
