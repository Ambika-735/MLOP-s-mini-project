# SecureDocVerify — Digital Document Verification & CNN Visual Tamper Screening

SecureDocVerify is an MLOps mini project (24AIM57, NHCE Institute of Technology) that combines **authoritative cryptographic verification** (SHA-256 hashing, RSA-PSS digital signatures, and a tamper-evident SQLite hash chain) with an **advisory PyTorch CNN** that screens rendered certificate PDFs for visual forgery artifacts.

## Features

- **Authoritative crypto checks:**
  - SHA-256 document fingerprinting
  - Passphrase-protected 2048-bit RSA-PSS digital signatures
  - Tamper-evident hash chain across all certificate records
  - Verification outcomes: `AUTHENTIC`, `TAMPERED`, `INVALID`, `REVOKED`
- **Advisory AI screening (PyTorch + MLflow):**
  - 1,200-image synthetic certificate dataset generator (`ml/generate_dataset.py`)
  - ANOVA F-test & PCA exploratory analysis (`ml/eda.py`)
  - 3 tracked CNN experiments (`ml/train.py`) with model export & metadata (`models/metadata.json`)
  - Thread-safe lazy inference wrapper with graceful fallback (`ml/inference.py`)
- **Web app & admin dashboard (Flask + Bootstrap):**
  - Public certificate verification (`/verify`) and public key download (`/public-key`)
  - CSRF-protected admin login, certificate registration, search, download, and revocation
  - Health endpoint (`/health`) exposing DB, key, and CNN readiness status
- **MLOps tooling:**
  - Unit & integration tests (`tests/`) compatible with `pytest` and `unittest`
  - `ruff` linting & coverage config (`pyproject.toml`)
  - Production `Dockerfile` (CPU-only PyTorch, Gunicorn, non-root user, healthcheck) and `docker-compose.yml`
  - GitHub Actions CI pipeline (`.github/workflows/ci.yml`)

## Project Structure

```text
├── app.py                   # Flask entrypoint, routes, CSRF, security headers, /health
├── config.py                # Env-driven settings (.env support)
├── crypto_utils.py          # SHA-256, RSA-PSS sign/verify, hash-chain calculation
├── database.py              # SQLite schema & safe column migrations
├── registry.py              # Registration, verification, revocation, hash-chain checks
├── seed_data.py             # Generates sample PDFs and registers demo records
├── tamper_db_demo.py        # Demo script simulating direct DB tampering
├── ml/
│   ├── config.py            # Shared ML paths & hyperparameters
│   ├── generate_dataset.py  # 1,200-image synthetic PDF/PNG dataset generator
│   ├── eda.py               # ANOVA/PCA EDA plots and JSON summary
│   ├── model.py             # BaselineCNN and TamperCNN architectures
│   ├── train.py             # 3 MLflow-tracked CNN experiments + export
│   ├── pdf_render.py        # pypdfium2 rendering helper
│   └── inference.py         # Thread-safe lazy CNN inference + fallback
├── models/
│   └── metadata.json        # Exported winner metrics & version metadata (*.pt is gitignored)
├── reports/                 # Committed EDA & experiment plots/JSON summaries
├── templates/ & static/     # Jinja2 HTML views, CSS, and JS helpers
├── tests/                   # Unit & integration tests
├── Dockerfile               # Container image definition
├── docker-compose.yml       # Local stack (+ optional MLflow UI profile)
├── requirements.txt         # Runtime dependencies
├── requirements-dev.txt     # Runtime + test/lint dependencies
└── .github/workflows/ci.yml # Lint, test, coverage, and Docker build checks
```

## Quick Start (Local)

1. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv .venv
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   # Linux/macOS:        source .venv/bin/activate
   pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-dev.txt
   ```

2. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set strong values for `FLASK_SECRET_KEY`, `KEY_PASSPHRASE`, and `ADMIN_PASSWORD`.

3. **(Optional) Generate dataset, run EDA, and train the CNN**
   Because `data/`, `models/*.pt`, `mlruns/`, and `mlflow.db` are gitignored, regenerate the trained checkpoint locally when enabling CNN screening:
   ```bash
   python -m ml.generate_dataset --total 1200 --seed 42
   python -m ml.eda
   python -m ml.train --epochs 6
   ```
   To inspect runs in MLflow UI:
   ```bash
   mlflow ui --backend-store-uri sqlite:///mlflow.db
   ```
   *(Note: if you set `MLFLOW_TRACKING_URI=file:./mlruns` in `.env`, pass `--backend-store-uri file:./mlruns` instead.)*

4. **Seed sample certificates & run the app**
   ```bash
   python seed_data.py
   python app.py
   ```
   Open `http://localhost:5000` (health check at `http://localhost:5000/health`).

5. **Try the DB tamper detection demo**
   ```bash
   python tamper_db_demo.py CERT-2024-002
   # Refresh Admin Dashboard -> Hash-Chain card turns red!
   python tamper_db_demo.py CERT-2024-002 --restore
   ```

## Current CNN Experiment Summary

From [models/metadata.json](models/metadata.json) (1,200 synthetic certificates, 840/180/180 split, threshold `0.5`):

| Experiment | Params | Accuracy | Precision | Recall | F1 | ROC-AUC | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp1_baseline_cnn` | 5,154 | 0.5000 | 0.5000 | 1.0000 | 0.6667 | 0.8652 | 11.23 ms |
| `exp2_tamper_cnn_bn` | 53,018 | 0.7833 | 1.0000 | 0.5667 | 0.7234 | 0.9999 | 4.19 ms |
| **`exp3_tamper_cnn_aug` (exported)** | 53,018 | 0.7611 | 0.6975 | 0.9222 | **0.7943** | 0.9211 | 4.26 ms |

## Running with Docker

```bash
cp .env.example .env   # fill in real values
docker compose up --build
```
To also launch the MLflow UI on port `5001`:
```bash
docker compose --profile mlflow up --build
```

## Testing & Linting

```bash
ruff check .
pytest --cov=. --cov-report=term-missing
```
Without pytest installed, the test suite also runs directly with Python's standard library:
```bash
python -m unittest discover -s tests -v
```
