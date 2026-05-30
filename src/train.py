from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from config import CONFIG 
from dataset import get_dataloaders
from model import EmotionClassifier  
from utils import (
    compute_metrics,
    ensure_supported_python,
    ensure_dir,
    get_device,
    move_batch_to_device,
    save_checkpoint,
    set_seed,
)

def train_one_epoch(
    model: EmotionClassifier,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device
) -> dict[str, float]:
    
    model.train()

    total_loss = 0.0
    all_predictions: list[int] = []
    all_labels: list[int] = []

    progress_bar = tqdm(dataloader, desc="training", leave=False)


    for batch in progress_bar:
        batch = move_batch_to_device(batch, device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(
            input_ids=batch["input_ids"],
            attention_mask = batch["attention_mask"]
        )

        loss = loss_fn(logits, batch["labels"])

        loss.backward()

        clip_grad_norm_(
            model.parameters(),
            max_norm = CONFIG.gradient_clip_value
        )

        optimizer.step()

        total_loss+=loss.item()

        predictions = logits.argmax(dim=1)

        all_predictions.extend(predictions.detach().cpu().tolist())
        all_labels.extend(batch["labels"].detach().cpu().tolist())

        progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

    average_loss = total_loss / len(dataloader)
    metrics = compute_metrics(all_labels, all_predictions)
    metrics["loss"] = average_loss

    return metrics

@torch.no_grad()
def validate(
    model:EmotionClassifier,
    dataloader:DataLoader,
    loss_fn: nn.Module,
    device: torch.device
) -> dict[str:float]:
    
    model.eval()


    total_loss = 0.0
    all_predictions: list[int] = []
    all_labels: list[int] = []

    progress_bar = tqdm(dataloader, desc="Validation", leave=False)

    for batch in progress_bar:
        batch = move_batch_to_device(batch, device)

        logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )

        loss = loss_fn(logits, batch["labels"])

        total_loss += loss.item()

        predictions = logits.argmax(dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(batch["labels"].cpu().tolist())

    average_loss = total_loss / len(dataloader)
    metrics = compute_metrics(all_labels, all_predictions)
    metrics["loss"] = average_loss

    return metrics

def print_metrics(prefix: str, metrics: dict[str, float]) -> None:
    """
    Pretty-print metrics to the terminal.
    """
    print(
        f"{prefix} | "
        f"loss: {metrics['loss']:.4f} | "
        f"accuracy: {metrics['accuracy']:.4f} | "
        f"macro_f1: {metrics['macro_f1']:.4f} | "
        f"weighted_f1: {metrics['weighted_f1']:.4f}"
    )

def main() -> None:
    ensure_supported_python()
    set_seed(CONFIG.random_seed)

    ensure_dir(CONFIG.checkpoints_dir)
    ensure_dir(CONFIG.reports_dir)

    device = get_device()
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(CONFIG.pretrained_model_name)

    dataloaders = get_dataloaders(CONFIG, tokenizer)

    model = EmotionClassifier(CONFIG)
    model.to(device)

    loss_fn = nn.CrossEntropyLoss()

    optimizer = AdamW(
        params=[parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=CONFIG.learning_rate,
        weight_decay=CONFIG.weight_decay,
    )

    best_validation_f1 = -1.0

    for epoch in range(1, CONFIG.num_epochs + 1):
        print(f"\nEpoch {epoch}/{CONFIG.num_epochs}")

        train_metrics = train_one_epoch(
            model=model,
            dataloader=dataloaders["train"],
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=device,
        )

        validation_metrics = validate(
            model=model,
            dataloader=dataloaders["validation"],
            loss_fn=loss_fn,
            device=device,
        )

        print_metrics("Train", train_metrics)
        print_metrics("Validation", validation_metrics)

        save_checkpoint(
            path=CONFIG.last_model_path,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_validation_f1=best_validation_f1,
            config_dict=CONFIG.to_dict(),
            label_names=CONFIG.label_names,
        )

        current_validation_f1 = validation_metrics["macro_f1"]

        if current_validation_f1 > best_validation_f1:
            best_validation_f1 = current_validation_f1

            save_checkpoint(
                path=CONFIG.best_model_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_validation_f1=best_validation_f1,
                config_dict=CONFIG.to_dict(),
                label_names=CONFIG.label_names,
            )

            print(
                f"Saved new best model to {CONFIG.best_model_path} "
                f"with validation macro F1: {best_validation_f1:.4f}"
            )

    print("\nTraining complete.")
    print(f"Best validation macro F1: {best_validation_f1:.4f}")
    print(f"Best model saved at: {CONFIG.best_model_path}")


if __name__ == "__main__":
    main()

