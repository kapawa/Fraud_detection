# Account-Opening Fraud Model: Memo and Scoring API

**Recommendation in one paragraph.** Score every new account application with the model in this repo and send the top ~1% by *expected dollar loss* (probability x credit limit) to manual review, which is about 1,200 applications a month at current volume. On two held-out months this ranking prevented about 18-20% more exposure than ranking by probability alone, while the model separated fraud from legitimate applications at ROC-AUC 0.89 (recall 53-56% at a 5% false-positive rate). Applications below the review line but above the $15 review cost should get a cheaper step-up check, not a decline. Recalibrate the probabilities every month, because calibration drifted by +6% and -22% across the two test months.

**Live demo:** [fraud-detection-api-39uj.onrender.com/docs](https://fraud-detection-api-39uj.onrender.com/docs) (free tier: the first request can take 30-50 seconds to wake the service).

## 1. Problem

A bank wants to catch fraudulent account applications before the account is opened. Fraud is rare (about 1% of applications), the review team has a fixed capacity, and fraud losses differ by an order of magnitude depending on the credit limit requested. The question is not "what is the F1 score" but: **given a fixed number of reviews a month, which applications should the team look at, and how much does that protect?**

This is version 2 of the project. Version 1 (kept in `notebooks/archive/`) used a random split on a 12,000-row sample with 23 frauds in the test set and tuned F1 at a 0.5 threshold. Version 2 rebuilds the evaluation so a fraud team could trust it.

## 2. Data

[Bank Account Fraud (BAF) suite, NeurIPS 2022](https://github.com/feedzai/bank-account-fraud), `Base.csv`: 1,000,000 synthetic account applications over 8 months, 32 columns, about 1.1% fraud. Properties that shaped the work:

- **Drift.** Fraud rate rises from 1.00% (train) to 1.18% (validation) to 1.40% (test) while monthly volume falls.
- **Missing values are encoded as negatives.** A missing previous address has a 1.31% fraud rate against 0.28% when present (4.7x), so missingness is itself a signal.
- **No customer ID**, so per-customer behavioral history is not available. Exposure is the proposed credit limit.

| Period | Months | Applications | Frauds | Fraud rate |
| --- | --- | --- | --- | --- |
| Train | 0-4 | 675,666 | 6,740 | 1.00% |
| Validation | 5 | 119,323 | 1,411 | 1.18% |
| Test | 6-7 | 205,011 | 2,878 | 1.40% |

## 3. Approach

- **Time-based split, no leakage.** Models are fit on months 0-4, chosen on month 5, and the test months were scored **once** with every choice frozen.
- **One evaluation function** (`evaluation.py`): PR-AUC, ROC-AUC, recall at 5% false-positive rate, precision and recall at a fixed alert count, lift, and fraud dollars caught. Differences between models use a **paired bootstrap** (same resampled rows for every model).
- **Models.** Logistic regression and XGBoost. XGBoost was tuned on month 4 and reported on month 5, so the number I report was not the one used to pick the configuration.
- **Class imbalance.** Class weights were compared with SMOTE (inside an imbalanced-learn pipeline). SMOTE showed no significant gain (+0.011 PR-AUC, CI -0.002 to 0.024), so class weights were kept.
- **Features.** Missing-value flags for three columns. I also built 11 engineered features (velocity ratios, limit-to-income and others); none beat noise once XGBoost was tuned, so they are not in the final model.
- **Calibration.** Class weighting inflates probabilities, so the final scores are Platt-calibrated on validation. Dollar calculations use the calibrated probability.
- **Final model.** XGBoost (depth 3, 600 trees, learning rate 0.05, `scale_pos_weight` 99.25) on raw columns plus three missing flags, then Platt scaling.

## 4. Results

### Held-out test (months 6 and 7, run once)

| Metric | Month 6 | Month 7 |
| --- | --- | --- |
| Applications / frauds | 108,168 / 1,450 | 96,843 / 1,428 |
| ROC-AUC | 0.894 | 0.896 |
| Recall at 5% false-positive rate | 52.8% | 55.9% |
| Precision in the top 1,200 alerts | 26.3% | 30.0% |
| Lift in the top 1,200 (vs random) | 19.6x | 20.3x |
| PR-AUC (compare only within a month) | 0.182 | 0.219 |

XGBoost beats logistic regression on PR-AUC by +0.021 (95% CI 0.014 to 0.030) in month 6 and +0.025 (0.012 to 0.037) in month 7. Both intervals exclude zero. At the top 1,200 alone the gain is clear only in month 7.

### Alert policies on test (review cost $15, capacity 1,200 a month)

| Policy | Month 6: frauds / prevented / net | Month 7: frauds / prevented / net |
| --- | --- | --- |
| Top 1,200 by **expected loss** | 284 / $441k / $423k | 318 / $517k / $499k |
| Top 1,200 by probability | 315 / $371k / $353k | 360 / $441k / $423k |
| Cost rule, no capacity limit | 929 / $975k / $794k (12,019 reviews) | 857 / $950k / $820k (8,711 reviews) |

"Prevented" is the credit limit of caught frauds, assuming a stopped fraud saves 100% of the limit. "Net" subtracts $15 per review.

## 5. Business recommendation

1. **Rank by expected loss and review the top ~1%.** It prevents $70k-$76k more exposure a month than ranking by probability (about +18% to +20%), and catches 31-42 fewer frauds. If the business values stopping every fraudster over dollars, use probability ranking instead; the choice is a policy one.
2. **Capacity is the binding constraint.** The cost rule says reviewing about 9,000-12,000 applications a month is worthwhile at $15 per review, ten times the 1,200 available. Either add reviewers, or send the next tier to a cheaper automated step-up check (the API returns this as `step_up`). Do not decline on this tier.
3. **Recalibrate monthly.** Mean predicted risk was 6% too high in month 6 and 22% too low in month 7. Operate on a fixed alert count, and use the cost rule only to size capacity.
4. **Monitor** the share of applications with a missing previous address (it rose from about 70% to 83%), mean predicted against observed fraud rate, and the age mix of alerts.

## 6. Limitations

- **The data is synthetic and anonymized.** Category codes (housing BA, payment AA-AE) carry no interpretable meaning, and the benchmark has injected drift.
- **Dollar figures are exposure, not realized loss.** They assume a 100% loss on a missed fraud, a 100% stop rate and a $15 review. These are assumptions; I varied them in a sensitivity grid but did not estimate them from operations.
- **Blind spots.** 58% of frauds are on limits of $500 or less, where recall is only 14.7% (78.6% above $1,500). Applicants aged 25 or under are caught 8.7% of the time. 95.5% of frauds have a missing previous address, so frauds that supply one are almost never flagged.
- **Age.** Applicants aged 50 or over are alerted 5.2x as often (3.00% vs 0.58%) at the same alert precision (29.1% in both groups), but their false-positive rate is 2.17% against 0.42%. Equal precision and equal false-positive rates cannot both hold when fraud rates differ. This needs compliance review, and alerts should lead to step-up verification, not declines. Removing the age column alone would not remove the effect, because other fields correlate with age.
- **One frozen run on two months.** Rolling-origin evaluation would show how performance varies over time.
- **Explanations are relative.** Reason codes are on the class-weighted log-odds scale. They rank reasons against each other and are not probabilities.

## 7. Next steps

1. Refit the calibrator monthly on the latest labeled month, and alert if mean predicted risk drifts more than ~10% from observed.
2. Retrain without age on validation to size the performance cost, and test whether other fields act as proxies.
3. Evaluate a separate threshold or model for low-limit applications.
4. Rolling-origin evaluation, and a wider hyperparameter search.

## 8. Scoring API

`POST /score` takes one application and returns a calibrated probability, expected loss, an action and reason codes. Unknown fields may be `null`. Inputs are validated (categories, ranges, no extra fields). If the model fails to load, the API returns 503.

| Field | Meaning |
| --- | --- |
| `fraud_probability` | Calibrated probability of fraud |
| `expected_loss_usd` | Probability x credit limit x loss assumptions |
| `action` | `review` if expected loss is at or above the capacity threshold; `step_up` if above the $15 review cost; otherwise `approve` |
| `reason_codes` | Up to 3 features that raised the score most, with input values |
| `raw_score`, `model_version` | For debugging and audit |

Example response from the live service for the pre-filled example application (a $200 limit):

```json
{
  "model_version": "xgb-final-2026-12",
  "fraud_probability": 0.03237,
  "expected_loss_usd": 6.47,
  "action": "approve",
  "reason_codes": [
    {"feature": "housing_status", "input_value": "BA", "contribution": 0.662},
    {"feature": "device_os", "input_value": "windows", "contribution": 0.431},
    {"feature": "current_address_months_count", "input_value": 52, "contribution": 0.33}
  ],
  "raw_score": 0.66692
}
```

Expected loss is 3.2% x $200 = $6.47, below the $15 review cost, so the action is `approve`. Reason-code contributions are on the class-weighted log-odds scale (relative only).

Other routes: `GET /health`, `GET /model-info`. Thresholds and cost assumptions are in `serving_config.json`.

```bash
cd api
pip install -r requirements.txt
uvicorn main:app --reload      # then open http://127.0.0.1:8000/docs
pip install pytest httpx && MODEL_DIR=. pytest -q test_api.py
```

The API was checked against the notebook: scoring 1,000 validation applications through `main.score_frame` reproduces the notebook's calibrated probabilities exactly (max difference 0.0).

## Repository layout

| Path | Purpose |
| --- | --- |
| `notebooks/fraud_detection.ipynb` | Full analysis (v2), in the order the work was done |
| `notebooks/evaluation.py`, `notebooks/features.py` | Metrics, paired bootstrap, and missing-value flags used by the notebook |
| `notebooks/archive/v1_Fraud_Detection.ipynb` | Version 1 (random split on a 12,000-row sample), kept for comparison |
| `api/main.py`, `api/test_api.py` | Scoring API and its tests |
| `api/features.py` | Copy of `notebooks/features.py` (the API must use the same code as training) |
| `api/serving_config.json` | Model version, thresholds, cost assumptions, library versions |
| `api/xgb_final.joblib`, `api/platt_cal_xgb_final.joblib` | Model and calibrator |
| `results/` | Result tables and figures saved by the notebook |
| `data/README.md` | Where to get the data (not included) |

The BAF data is not included. Download `Base.csv` from the [BAF repository](https://github.com/feedzai/bank-account-fraud) and set the path in the notebook.
