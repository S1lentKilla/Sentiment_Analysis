import argparse
from pathlib import Path

import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data import SentimentDataset, encode_labels, load_dataframe
from metrics import compute_classification_metrics
from utils import save_json


def build_eval_loader(df, tokenizer, text_column, label_column, max_length, batch_size):
    encodings = tokenizer(
        df[text_column].tolist(),
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    )
    labels = df[label_column].tolist()
    dataset = SentimentDataset(encodings, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            preds = torch.argmax(logits, dim=-1)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(batch["labels"].cpu().tolist())

    return all_labels, all_preds


def main(args):
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)

    label2id = model.config.label2id
    if not label2id:
        label2id = {"negative": 0, "neutral": 1, "positive": 2}

    df = load_dataframe(args.data_path, args.text_column, args.label_column)
    df, label2id = encode_labels(df, args.label_column, tuple(label2id.keys()))

    loader = build_eval_loader(
        df,
        tokenizer,
        args.text_column,
        args.label_column,
        args.max_length,
        args.batch_size,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    y_true, y_pred = evaluate(model, loader, device)

    metric_scores = compute_classification_metrics(y_true, y_pred)
    labels_order = list(range(len(label2id)))
    id2label = {v: k for k, v in label2id.items()}
    target_names = [id2label[i] for i in labels_order]

    cm = confusion_matrix(y_true, y_pred, labels=labels_order)
    report = classification_report(
        y_true,
        y_pred,
        labels=labels_order,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    result = {
        "metrics": metric_scores,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "label_order": target_names,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "eval_results.json"
    save_json(result, str(output_file))

    print(result["metrics"])
    print(f"Saved evaluation report to: {output_file}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained sentiment model")
    parser.add_argument("--model-dir", type=str, default="artifacts")
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="artifacts")
    parser.add_argument("--text-column", type=str, default="text")
    parser.add_argument("--label-column", type=str, default="label")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
