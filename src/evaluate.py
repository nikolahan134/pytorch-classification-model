from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer

# Make it possible to import config.py from the project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


from config import CONFIG
from dataset import get_dataloader_for_split
from model import EmotionClassifier
from utils import (  # noqa: E402
    compute_metrics,
    ensure_supported_python,
    ensure_dir,
    get_device,
    load_checkpoint,
    move_batch_to_device,
    save_json,
    save_text,
)

@torch.no_grad()
def evaluate_model(
    model:EmotionClassifier,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device
) -> tuple[dict[str, float], list[int], list[int]]:
    
    model.eval()

    total_loss = 0.0
    all_predictions: list[int] = []
    all_labels: list[int] = []

    progress_bar = tqdm(dataloader, desc="Testing", leave=False)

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

    metrics = compute_metrics(all_labels, all_predictions)
    metrics["loss"] = total_loss / len(dataloader)

    return metrics, all_labels, all_predictions

def save_confusion_matrix_plot(
    y_true: list[int],
    y_pred: list[int],
    label_names: list[str],
    output_path: Path,
) -> None:
    """
    Save a confusion matrix visualization.

    Rows are true labels.
    Columns are predicted labels.
    """
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    ensure_dir(output_path.parent)

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(label_names))),
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    image = ax.imshow(matrix)
    fig.colorbar(image, ax=ax)

    ax.set_title("Emotion Classifier Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    ax.set_xticks(range(len(label_names)))
    ax.set_yticks(range(len(label_names)))
    ax.set_xticklabels(label_names, rotation=45, ha="right")
    ax.set_yticklabels(label_names)

    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            ax.text(
                column_index,
                row_index,
                str(matrix[row_index, column_index]),
                ha="center",
                va="center",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    ensure_supported_python()
    from sklearn.metrics import classification_report

    ensure_dir(CONFIG.reports_dir)

    device = get_device()
    print(f"Using device: {device}")

    print(f"Loading checkpoint from: {CONFIG.best_model_path}")
    checkpoint = load_checkpoint(CONFIG.best_model_path, device=torch.device("cpu"))

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        CONFIG.pretrained_model_name,
        local_files_only=True,
    )

    print("Loading test dataset...")
    test_loader = get_dataloader_for_split(
        config=CONFIG,
        tokenizer=tokenizer,
        split_name="test",
    )

    print("Loading model...")
    model = EmotionClassifier(CONFIG, local_files_only=True)

    print("Loading model weights...")
    model.load_state_dict(checkpoint["model_state_dict"])

    print(f"Moving model to {device}...")
    model.to(device)

    loss_fn = nn.CrossEntropyLoss()

    print("Running evaluation...")
    metrics, y_true, y_pred = evaluate_model(
        model=model,
        dataloader=test_loader,
        loss_fn=loss_fn,
        device=device,
    )

    report = classification_report(
        y_true,
        y_pred,
        target_names=CONFIG.label_names,
        digits=4,
        zero_division=0,
    )

    save_json(metrics, CONFIG.metrics_path)
    save_text(report, CONFIG.classification_report_path)

    save_confusion_matrix_plot(
        y_true=y_true,
        y_pred=y_pred,
        label_names=CONFIG.label_names,
        output_path=CONFIG.confusion_matrix_path,
    )

    print("\nTest metrics")
    print(f"loss: {metrics['loss']:.4f}")
    print(f"accuracy: {metrics['accuracy']:.4f}")
    print(f"macro_f1: {metrics['macro_f1']:.4f}")
    print(f"weighted_f1: {metrics['weighted_f1']:.4f}")

    print("\nClassification report")
    print(report)

    print(f"Saved metrics to: {CONFIG.metrics_path}")
    print(f"Saved classification report to: {CONFIG.classification_report_path}")
    print(f"Saved confusion matrix to: {CONFIG.confusion_matrix_path}")


if __name__ == "__main__":
    main()
