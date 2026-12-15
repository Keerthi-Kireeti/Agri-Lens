# AgriLens

AgriLens is a local agricultural text classification application. It predicts whether a multilingual agricultural news chunk is **wheat relevant** or an **other topic**, then shows the keywords, statistical features, and sample-dependent model weights behind the result.

The roadmap did not include a separate project abstract or category taxonomy. To avoid inventing labels, this implementation uses the FAO Data Lab wheat commodity relevance dataset and keeps its two source labels. This is a wheat relevance classifier; it is not a general classifier for crop, livestock, weather, soil, or plant disease categories.

## Current measured result

The trained artifact and reports in this workspace were generated from the dataset's published splits. On its untouched test split (762 records), the dynamic fusion model measured **83.46% accuracy** and **0.8294 macro F1**. The contextual Logistic Regression baseline measured 83.33% accuracy and 0.8257 macro F1. The full comparison, precision, recall, weighted metrics, class results, and confusion matrices are in [the evaluation report](reports/model_evaluation.md) and [the evaluation chart](reports/model_evaluation.svg).

These are scores against the dataset's labels. The dataset card describes the wheat relevance labels as automatically generated with GPT-5 nano. Treat them as weak labels, not human adjudication. The data is multilingual; the published split does not provide language-specific scores, so the aggregate metric does not establish equal performance for every language.

## Features

- Keyword, statistical, and contextual n-gram feature streams, each trained as a separate classifier.
- Validation-calibrated component probabilities and sample-dependent fusion weights. A component's share changes with its normalized prediction entropy and validation macro F1. The selected fusion parameters come from the validation split; the test split is only used for the reported final comparison.
- A FastAPI backend for text classification, document uploads, feature analysis, retrieval, history, and model evaluation.
- SQLite history and document metadata; original documents are stored locally under `uploads/`.
- TXT, PDF, and DOCX upload and extraction, with size and content limits.
- Responsive browser dashboard with evaluation charts, confusion matrices, prediction features, document search, and history.
- Reproducible training, reports, tests, and Docker deployment files.

## Quick start (Windows PowerShell)

Python 3.14 was used to generate and exercise the included model. The project dependencies and model artifact versions are recorded in `reports/model_evaluation.json`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If the included model is missing or you want to retrain it, run:

```powershell
.\.venv\Scripts\python.exe -m ml.train
```

Start the local application:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. Interactive API documentation is at <http://127.0.0.1:8000/api/docs>.

`run.ps1` creates the virtual environment and installs dependencies on first use. Pass `-Train` to retrain before the server starts:

```powershell
.\run.ps1
.\run.ps1 -Train
```

## Training and data

The source data is packaged in `data/raw/` so training works without a network connection. If those files are removed, `python -m ml.train` downloads the public parquet splits from Hugging Face. To use the project's venv in PowerShell, prefix that command with `\.venv\Scripts\python.exe`.

Dataset: [FAO Data Lab AMIS Wheat Commodity Media Dataset](https://huggingface.co/datasets/faodl/amis-agri-wheat). Dataset card license: MIT. Cite the source and check its card for attribution and current conditions. The source has 3,622 train, 759 validation, and 762 test chunks. Source article IDs do not overlap between splits; IDs are not model features. Details are in [data/README.md](data/README.md).

Training fits Logistic Regression over keyword counts, Random Forest over statistical features, and Logistic Regression over word and character TF-IDF n-grams. Complement Naive Bayes and Linear SVM are additional comparison baselines. Validation data chooses component calibration and fusion parameters. The untouched test split supplies the final reported comparisons. Training writes:

- `models/agri_fusion.joblib` — model streams, vectorizers, calibration, and fusion settings.
- `reports/model_evaluation.json` — full measured metrics, confusion matrices, split counts, and environment versions.
- `reports/model_evaluation.md` — readable evaluation and limitations.
- `reports/model_evaluation.svg` — standalone accuracy and macro-F1 chart.

## API

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/api/health` | Runtime and model readiness |
| `POST` | `/api/classify` | Classify and save text |
| `POST` | `/api/feature-analysis` | Analyze text features without saving a record |
| `POST` | `/api/documents` | Upload, classify, and store TXT, PDF, or DOCX |
| `GET` | `/api/documents?q=...` | Search uploaded documents |
| `GET` | `/api/documents/{id}` | Retrieve extracted document text |
| `GET` | `/api/documents/{id}/download` | Download the original file |
| `GET` | `/api/retrieval?q=...` | Find matching text in uploaded documents |
| `GET` | `/api/history?q=...` | Search saved predictions |
| `GET` | `/api/overview` | Workspace counts and recent classifications |
| `GET` | `/api/model` | Measured model report as JSON |
| `GET` | `/api/report` | Readable evaluation report |

Example request:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/api/classify `
  -Method Post -ContentType 'application/json' `
  -Body '{"text":"Paste text you want to classify here."}'
```

## Tests

The test suite exercises the real trained model against examples from both source labels, dynamic fusion, input validation, text analysis, document upload/storage/retrieval/download, history, report routes, and static frontend assets.

```powershell
.\.venv\Scripts\python.exe -m pytest -q backend/tests
```

## Configuration

Copy `.env.example` and set these environment variables as needed:

- `AGRI_DATABASE_URL` — SQLite by default; SQLAlchemy URLs are accepted.
- `AGRI_MODEL_PATH` — trained joblib model.
- `AGRI_REPORT_PATH` — generated JSON evaluation report.
- `AGRI_UPLOAD_DIR` — original document storage.
- `AGRI_MAX_UPLOAD_MB` — maximum upload size, 10 MB by default.

The supplied deployment binds the local development server to loopback. It has no user authentication; add an authentication and authorization layer before exposing it to multiple users.

## Project map

See [the architecture and workflow](docs/architecture.md) for the system diagram and phase checklist.
