import argparse
import json
from pathlib import Path
import re

import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class PredictRequest(BaseModel):
    text: str
    max_length: int = 128


def load_id2label(model_dir: str):
    mapping_file = Path(model_dir) / "id2label.json"
    if mapping_file.exists():
        with open(mapping_file, "r", encoding="utf-8") as f:
            id2label = json.load(f)
        return {int(k): v for k, v in id2label.items()}
    return None


def is_likely_english(text: str) -> bool:
    letters = re.findall(r"[A-Za-z]", text)
    cjk = re.findall(r"[\u4e00-\u9fff]", text)
    return len(letters) > 0 and len(letters) >= len(cjk)


def detect_language_tag(text: str) -> str:
    if re.search(r"[A-Za-z]", text):
        return "英文"
    if re.search(r"[\u4e00-\u9fff]", text):
        return "中文"
    if re.search(r"[\u3040-\u30ff]", text):
        return "日文"
    if re.search(r"[\uac00-\ud7af]", text):
        return "韩文"
    return "其他语言"


def create_app(model_dir: str, en_model_dir: str | None = None):
    app = FastAPI(title="Transformer Sentiment API", version="1.0.0")
    web_dir = Path(__file__).resolve().parent.parent / "web"

    # Auto-discover optional English model for easier routing when user did not pass args.
    if en_model_dir is None:
        auto_en_dir = Path(__file__).resolve().parent.parent / "artifacts_en_3class"
        if auto_en_dir.exists():
            en_model_dir = str(auto_en_dir)

    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    id2label = load_id2label(model_dir)
    if id2label is None:
        cfg_map = model.config.id2label
        id2label = {int(k): v for k, v in cfg_map.items()}

    en_model = None
    en_tokenizer = None
    en_id2label = None
    if en_model_dir:
        en_path = Path(en_model_dir)
        if en_path.exists():
            en_model = AutoModelForSequenceClassification.from_pretrained(en_model_dir)
            en_tokenizer = AutoTokenizer.from_pretrained(en_model_dir)
            en_id2label = load_id2label(en_model_dir)
            if en_id2label is None:
                cfg_map = en_model.config.id2label
                en_id2label = {int(k): v for k, v in cfg_map.items()}

    default_model_name = str(getattr(model.config, "_name_or_path", model_dir))
    english_model_name = None
    if en_model is not None:
        english_model_name = str(getattr(en_model.config, "_name_or_path", en_model_dir))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    if en_model is not None:
        en_model.to(device)
        en_model.eval()

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "device": str(device),
            "default_model_dir": model_dir,
            "default_model_name": default_model_name,
            "english_model_dir": en_model_dir if en_model is not None else None,
            "english_model_name": english_model_name,
        }

    @app.get("/")
    def home():
        index_file = web_dir / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return {"message": "Web UI not found. Place files under /web directory."}

    @app.get("/favicon.ico")
    def favicon():
        icon_file = web_dir / "favicon.svg"
        if icon_file.exists():
            return FileResponse(icon_file)
        return {"message": "favicon not found"}

    @app.post("/predict")
    def predict(req: PredictRequest):
        language_tag = detect_language_tag(req.text)
        detected_language = "english" if language_tag == "英文" or is_likely_english(req.text) else "non-english"
        use_english = en_model is not None and detected_language == "english"
        current_model = en_model if use_english else model
        current_tokenizer = en_tokenizer if use_english else tokenizer
        current_id2label = en_id2label if use_english else id2label
        source = "english" if use_english else "default"
        if use_english:
            model_tag = "英文模型"
        elif detected_language == "english":
            model_tag = "多语言模型(英文模型未启用)"
        else:
            model_tag = "多语言模型"

        encoded = current_tokenizer(
            req.text,
            truncation=True,
            padding=True,
            max_length=req.max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        with torch.no_grad():
            logits = current_model(**encoded).logits
            probs = torch.softmax(logits, dim=-1).squeeze(0)

        pred_id = int(torch.argmax(probs).cpu().item())
        labels = [current_id2label.get(i, str(i)) for i in range(len(probs))]
        return {
            "text": req.text,
            "predicted_id": pred_id,
            "predicted_label": current_id2label.get(pred_id, str(pred_id)),
            "labels": labels,
            "probabilities": probs.cpu().tolist(),
            "model_source": source,
            "model_tag": model_tag,
            "language_tag": language_tag,
        }

    return app


def parse_args():
    parser = argparse.ArgumentParser(description="Run FastAPI sentiment service")
    parser.add_argument("--model-dir", type=str, default="artifacts")
    parser.add_argument("--en-model-dir", type=str, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app = create_app(args.model_dir, args.en_model_dir)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)
