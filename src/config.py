from dataclasses import dataclass


@dataclass
class TrainConfig:
    model_name: str = "bert-base-chinese"
    max_length: int = 128
    batch_size: int = 16
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    num_epochs: int = 3
    warmup_ratio: float = 0.1
    dropout_prob: float = 0.1
    random_seed: int = 42
    text_column: str = "text"
    label_column: str = "label"
    label_names: tuple = ("negative", "neutral", "positive")


@dataclass
class PredictConfig:
    model_dir: str = "artifacts"
    max_length: int = 128
