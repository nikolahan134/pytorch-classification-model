from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


def ensure_supported_python() -> None:
    """
    Avoid native dependency crashes on Python versions not yet supported well
    by the PyTorch/Hugging Face data stack.
    """
    if sys.version_info >= (3, 14):
        version = ".".join(map(str, sys.version_info[:3]))
        raise RuntimeError(
            f"Python {version} is too new for this project's ML dependencies. "
            "Create the virtual environment with Python 3.11 or 3.12, then run "
            "`pip install -r requirements.txt` again."
        )


def set_seed(seed: int) -> None:
    """
    Make experiments more reproducible.

    This does not guarantee perfect reproducibility on every GPU system,
    but it reduces randomness.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """
    Choose GPU if available, otherwise CPU.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dir(path: Path) -> None:
    """
    Create a directory if it does not already exist.
    """
    path.mkdir(parents=True, exist_ok=True)


def move_batch_to_device(
    batch: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """
    Move tensor values in a batch to the selected device.

    Non-tensor values, such as raw text strings, stay unchanged.
    """
    moved_batch: dict[str, Any] = {}

    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved_batch[key] = value.to(device)
        else:
            moved_batch[key] = value

    return moved_batch


def compute_metrics(
    y_true: list[int],
    y_pred: list[int],
) -> dict[str, float]:
    """
    Compute common classification metrics.

    Macro F1 treats all classes equally.
    Weighted F1 accounts for class frequency.
    """
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    accuracy = accuracy_score(y_true, y_pred)

    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0,
        )
    )

    return {
        "accuracy": float(accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
    }


def save_json(data: dict[str, Any], path: Path) -> None:
    """
    Save a dictionary as a JSON file.
    """
    ensure_dir(path.parent)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def save_text(text: str, path: Path) -> None:
    """
    Save plain text to a file.
    """
    ensure_dir(path.parent)

    with path.open("w", encoding="utf-8") as file:
        file.write(text)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_validation_f1: float,
    config_dict: dict[str, Any],
    label_names: list[str],
) -> None:
    """
    Save model training state.

    A checkpoint lets us reload the model later for evaluation or inference.
    """
    ensure_dir(path.parent)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_validation_f1": best_validation_f1,
        "config": config_dict,
        "label_names": label_names,
    }

    torch.save(checkpoint, path)


def load_checkpoint(
    path: Path,
    device: torch.device,
) -> dict[str, Any]:
    """
    Load a saved checkpoint.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. "
            "Train the model first by running: python src/train.py"
        )

    try:
        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        # Older PyTorch versions do not support weights_only.
        checkpoint = torch.load(path, map_location=device)

    return checkpoint
