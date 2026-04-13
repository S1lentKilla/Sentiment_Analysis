from pathlib import Path
import json

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


class SentimentDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def load_dataframe(csv_path: str, text_column: str, label_column: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required_columns = {text_column, label_column}
    if not required_columns.issubset(df.columns):
        missing = required_columns.difference(df.columns)
        raise ValueError(f"Missing required columns: {missing}")

    df = df[[text_column, label_column]].dropna().copy()
    df[text_column] = df[text_column].astype(str).str.strip()
    df = df[df[text_column] != ""]
    return df


def encode_labels(df: pd.DataFrame, label_column: str, label_names: tuple):
    label2id = {name: idx for idx, name in enumerate(label_names)}
    if df[label_column].dtype != "int64" and df[label_column].dtype != "int32":
        unknown_labels = set(df[label_column].astype(str)) - set(label2id.keys())
        if unknown_labels:
            raise ValueError(
                f"Found unknown labels: {unknown_labels}. Allowed labels: {set(label2id.keys())}"
            )
        df[label_column] = df[label_column].astype(str).map(label2id)
    return df, label2id


def build_dataloader(
    df: pd.DataFrame,
    tokenizer,
    text_column: str,
    label_column: str,
    max_length: int,
    batch_size: int,
    shuffle: bool,
):
    encodings = tokenizer(
        df[text_column].tolist(),
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    )
    labels = df[label_column].tolist()
    dataset = SentimentDataset(encodings, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def save_label_mapping(label2id: dict, output_dir: str):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    with open(output_path / "label2id.json", "w", encoding="utf-8") as f:
        json.dump(label2id, f, ensure_ascii=False, indent=2)

    id2label = {str(v): k for k, v in label2id.items()}
    with open(output_path / "id2label.json", "w", encoding="utf-8") as f:
        json.dump(id2label, f, ensure_ascii=False, indent=2)
