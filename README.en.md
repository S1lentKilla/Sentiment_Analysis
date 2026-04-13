# Transformer Sentiment Analysis (English)

A Transformer-based sentiment analysis project with training, evaluation, API serving, and a web UI.

Github account:S1lentKilla

## Highlights

- 3-class sentiment classification: negative / neutral / positive
- Default multilingual model (works for Chinese, English, and other languages)
- Optional English-specialized model (English input is routed preferentially)
- One-click PowerShell workflow: install deps, prepare models, start API, open browser
- Web UI shows probabilities, model tag, and language tag

## Project Structure

- `src/train.py`: training
- `src/evaluate.py`: offline evaluation
- `src/predict.py`: CLI single-text inference
- `src/api.py`: FastAPI service
- `web/`: frontend assets
- `install-deps.ps1`: one-click dependency installation
- `prepare-model.ps1`: download and prepare model directory
- `run-all.ps1`: one-click end-to-end launcher

## Requirements

- Windows PowerShell 5.1+
- Python 3.9+

## Quick Start

### 1) Install dependencies

```powershell
.\install-deps.ps1
```

Optional: upgrade pip first

```powershell
.\install-deps.ps1 -UpgradePip
```

### 2) One-click run (prepare multilingual + English model by default)

```powershell
.\run-all.ps1
```

This script will automatically:

- Install dependencies (unless skipped)
- Validate/prepare multilingual model in `artifacts_cn_3class`
- Validate/prepare English model in `artifacts_en_3class` (unless skipped)
- Start API and open `http://127.0.0.1:8000/`

## Common Parameters (run-all.ps1)

- `-SkipInstall`: skip dependency installation
- `-UpgradePip`: upgrade pip before install
- `-ApiHost` / `-Port`: custom bind host and port
- `-ModelDir` / `-ModelName`: custom default multilingual model
- `-EnModelDir` / `-EnModelName`: custom English model
- `-SkipEnglishModel`: do not prepare or pass English model
- `-NoAutoPrepareModel`: strict mode, fail if model dir is invalid
- `-HfEndpoint`: model mirror endpoint (default `https://hf-mirror.com`)

Example: multilingual-only startup

```powershell
.\run-all.ps1 -SkipEnglishModel -SkipInstall
```

## Prepare Models Manually

Prepare default multilingual model:

```powershell
.\prepare-model.ps1 -ModelDir artifacts_cn_3class -ModelName "cardiffnlp/twitter-xlm-roberta-base-sentiment" -HfEndpoint "https://hf-mirror.com"
```

Prepare English model:

```powershell
.\prepare-model.ps1 -ModelDir artifacts_en_3class -ModelName "cardiffnlp/twitter-roberta-base-sentiment-latest" -HfEndpoint "https://hf-mirror.com"
```

## Run API Manually

Multilingual model only:

```powershell
python src/api.py --model-dir artifacts_cn_3class --host 0.0.0.0 --port 8000
```

Multilingual + English model:

```powershell
python src/api.py --model-dir artifacts_cn_3class --en-model-dir artifacts_en_3class --host 0.0.0.0 --port 8000
```

## Training and Evaluation

Train:

```powershell
python src/train.py --data-path data/train.csv --output-dir artifacts
```

Evaluate:

```powershell
python src/evaluate.py --model-dir artifacts --data-path data/test.csv --output-dir artifacts
```

CLI predict:

```powershell
python src/predict.py --model-dir artifacts_cn_3class --text "I absolutely love this product!"
```

## Dataset Format

CSV must include:

- `text`
- `label` (`negative` / `neutral` / `positive`)

Example:

```csv
text,label
This product is amazing,positive
The quality is poor,negative
It is okay,neutral
```

## UI and API

- Web UI: `http://127.0.0.1:8000/`
- Health endpoint: `GET /health`
- Predict endpoint: `POST /predict`

Request example:

```bash
curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d '{"text":"I absolutely love this product!"}'
```

## Troubleshooting

- Running `run-all.ps1` from `C:\Users\Administrator\Desktop\project` will fail:
  - Run it from `C:\Users\Administrator\Desktop\project\transformer`.
- UI shows "English model not enabled":
  - English model directory is missing, or startup used `-SkipEnglishModel`.
