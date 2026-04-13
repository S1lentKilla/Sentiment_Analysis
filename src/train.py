import argparse
from pathlib import Path

import torch
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from config import TrainConfig
from data import build_dataloader, encode_labels, load_dataframe, save_label_mapping
from metrics import compute_classification_metrics
from utils import save_json, set_seed


def evaluate(model, data_loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    losses = []

    with torch.no_grad():
        for batch in data_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            logits = outputs.logits

            preds = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(batch["labels"].cpu().tolist())
            losses.append(loss.item())

    metrics = compute_classification_metrics(all_labels, all_preds)
    metrics["loss"] = float(sum(losses) / max(len(losses), 1))
    return metrics


def train(args):
    cfg = TrainConfig(
        model_name=args.model_name,
        max_length=args.max_length,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_epochs=args.num_epochs,
        warmup_ratio=args.warmup_ratio,
        text_column=args.text_column,
        label_column=args.label_column,
    )
    set_seed(cfg.random_seed)

    df = load_dataframe(args.data_path, cfg.text_column, cfg.label_column)
    df, label2id = encode_labels(df, cfg.label_column, cfg.label_names)

    train_df, val_df = train_test_split(
        df,
        test_size=args.val_ratio,
        random_state=cfg.random_seed,
        stratify=df[cfg.label_column],
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)

    train_loader = build_dataloader(
        train_df,
        tokenizer,
        cfg.text_column,
        cfg.label_column,
        cfg.max_length,
        cfg.batch_size,
        shuffle=True,
    )
    val_loader = build_dataloader(
        val_df,
        tokenizer,
        cfg.text_column,
        cfg.label_column,
        cfg.max_length,
        cfg.batch_size,
        shuffle=False,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=len(label2id),
        id2label={v: k for k, v in label2id.items()},
        label2id=label2id,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    total_steps = len(train_loader) * cfg.num_epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    history = []
    best_f1 = -1.0
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(cfg.num_epochs):
        model.train()
        running_loss = 0.0

        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg.num_epochs}", leave=False)
        for batch in progress:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            progress.set_postfix(train_loss=running_loss / max(progress.n, 1))

        train_loss = running_loss / max(len(train_loader), 1)
        val_metrics = evaluate(model, val_loader, device)

        record = {
            "epoch": epoch + 1,
            "train_loss": float(train_loss),
            **val_metrics,
        }
        history.append(record)
        print(record)

        if val_metrics["f1_macro"] > best_f1:
            best_f1 = val_metrics["f1_macro"]
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            save_label_mapping(label2id, str(output_dir))

    save_json({"history": history, "best_f1_macro": best_f1}, str(output_dir / "train_metrics.json"))


def parse_args():
    parser = argparse.ArgumentParser(description="Train a Transformer-based sentiment classifier")
    parser.add_argument("--data-path", type=str, required=True, help="Path to CSV with text and label columns")
    parser.add_argument("--output-dir", type=str, default="artifacts", help="Directory to save model and metrics")
    parser.add_argument("--model-name", type=str, default="bert-base-chinese")
    parser.add_argument("--text-column", type=str, default="text")
    parser.add_argument("--label-column", type=str, default="label")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--num-epochs", type=int, default=3)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
