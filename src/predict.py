import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_mapping(model_dir: str):
    with open(Path(model_dir) / "id2label.json", "r", encoding="utf-8") as f:
        id2label = json.load(f)
    return {int(k): v for k, v in id2label.items()}


def predict_text(model, tokenizer, text: str, device, max_length: int = 128):
    encoded = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}

    model.eval()
    with torch.no_grad():
        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1).squeeze(0)

    pred_id = int(torch.argmax(probs).cpu().item())
    prob_list = probs.cpu().tolist()
    return pred_id, prob_list


def main(args):
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    id2label = load_mapping(args.model_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    pred_id, probs = predict_text(model, tokenizer, args.text, device, args.max_length)

    print(
        {
            "text": args.text,
            "predicted_label": id2label.get(pred_id, str(pred_id)),
            "predicted_id": pred_id,
            "probabilities": probs,
        }
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Run sentiment inference from trained model")
    parser.add_argument("--model-dir", type=str, default="artifacts")
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--max-length", type=int, default=128)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
