from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass
class TrainingConfig:
    """
    Central configuration for the whole project.

    Keeping configuration in one place makes the project easier to change.
    For example, if you want to switch from DistilBERT to BERT, you only
    need to change `pretrained_model_name` here.
    """

    # Project and dataset
    project_name: str = "emotion-classifier"
    dataset_name: str = "dair-ai/emotion"
    dataset_config_name: str = "split"

    # Pretrained transformer
    pretrained_model_name: str = "distilbert-base-uncased"

    # Labels from the dair-ai/emotion dataset
    label_names: list[str] = field(
        default_factory=lambda: [
            "sadness",
            "joy",
            "love",
            "anger",
            "fear",
            "surprise",
        ]
    )

    # Text processing
    max_length: int = 128

    # Training settings
    train_batch_size: int = 16
    eval_batch_size: int = 32
    num_epochs: int = 3
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    gradient_clip_value: float = 1.0
    random_seed: int = 42
    num_workers: int = 0

    # Custom classification head
    hidden_dims: list[int] = field(default_factory=lambda: [256, 128])
    dropout: float = 0.2

    # If True, only train the classification head.
    # If False, fine-tune the transformer too.
    freeze_transformer: bool = False

    # Output folders and files
    checkpoints_dir: Path = PROJECT_ROOT / "checkpoints"
    reports_dir: Path = PROJECT_ROOT / "reports"

    best_model_path: Path = checkpoints_dir / "best_model.pt"
    last_model_path: Path = checkpoints_dir / "last_model.pt"

    metrics_path: Path = reports_dir / "metrics.json"
    classification_report_path: Path = reports_dir / "classification_report.txt"
    confusion_matrix_path: Path = reports_dir / "confusion_matrix.png"

    @property
    def num_labels(self) -> int:
        return len(self.label_names)

    @property
    def label2id(self) -> dict[str, int]:
        return {label: index for index, label in enumerate(self.label_names)}

    @property
    def id2label(self) -> dict[int, str]:
        return {index: label for index, label in enumerate(self.label_names)}

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the config to a dictionary that is safe to save in checkpoints.
        Path objects are converted to strings.
        """
        raw_dict = asdict(self)
        clean_dict: dict[str, Any] = {}

        for key, value in raw_dict.items():
            if isinstance(value, Path):
                clean_dict[key] = str(value)
            else:
                clean_dict[key] = value

        clean_dict["num_labels"] = self.num_labels
        clean_dict["label2id"] = self.label2id
        clean_dict["id2label"] = self.id2label

        return clean_dict


CONFIG = TrainingConfig()
