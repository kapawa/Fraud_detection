# Scoring API

FastAPI service that scores one account application and returns a calibrated fraud probability,
expected loss in dollars, a recommended action (`review`, `step_up`, `approve`) and the top reasons.
See the repository README for the model, results and recommendation.

Live: https://fraud-detection-api-39uj.onrender.com/docs (free tier, the first request can take 30-50 seconds).

## Run locally
```bash
pip install -r requirements.txt
uvicorn main:app --reload
```
Open http://127.0.0.1:8000/docs and call `POST /score` (the example payload is pre-filled).

## Routes
| Route | Purpose |
| --- | --- |
| `POST /score` | Score one application (`/predict` is kept as an alias) |
| `GET /health` | Service status and model version |
| `GET /model-info` | Thresholds and cost assumptions in use |

Unknown values may be sent as `null`. Invalid values (unknown category codes, out-of-range numbers,
extra fields) return 422. If the model fails to load the API returns 503.

## Configuration
Thresholds, cost assumptions, model version and file names are in `serving_config.json`.
`MODEL_DIR` (environment variable) overrides the folder the files are loaded from.

## Tests
```bash
pip install pytest httpx
MODEL_DIR=. pytest -q test_api.py
```

## Deploy (Render)
Root directory `api`, build command `pip install -r requirements.txt`, start command
`uvicorn main:app --host 0.0.0.0 --port $PORT`, health check path `/health`, and the
`PYTHON_VERSION` environment variable set to the Python version that saved the model (3.13.18).
