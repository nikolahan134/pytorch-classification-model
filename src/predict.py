from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

# Make it possible to import config.py from the project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from config import CONFIG 
from model import EmotionClassifier
from utils import get_device, load_checkpoint 


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict emotion for a single text."
    )

    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Input text to classify.",
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CONFIG.best_model_path,
        help="Path to a saved model checkpoint.",
    )

    return parser.parse_args()
    
@torch.no_grad()
def predict_emotion(
    text: str,
    checkpoint_path: Path,
) -> tuple[str, dict[str, float]]:
    """
    Predict the emotion of one text.

    Returns the predicted label and a probability dictionary.
    """
    device = get_device()
    checkpoint = load_checkpoint(checkpoint_path, device=torch.device("cpu"))

    tokenizer = AutoTokenizer.from_pretrained(
        CONFIG.pretrained_model_name,
        local_files_only=True,
    )

    model = EmotionClassifier(CONFIG, local_files_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(device)
    model.eval()

    encoding = tokenizer(
        text,
        add_special_tokens=True,
        max_length=CONFIG.max_length,
        padding="max_length",
        truncation=True,
        return_attention_mask=True,
        return_tensors="pt",
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    probabilities = torch.softmax(logits, dim=1).squeeze(0)

    predicted_id = int(torch.argmax(probabilities).item())
    predicted_label = CONFIG.id2label[predicted_id]

    probability_by_label = {
        label: float(probabilities[index].cpu().item())
        for index, label in enumerate(CONFIG.label_names)
    }

    return predicted_label, probability_by_label


def main() -> None:
    args = parse_args()

    predicted_label, probability_by_label = predict_emotion(
        text=args.text,
        checkpoint_path=args.checkpoint,
    )

    print(f"\nText: {args.text}")
    print(f"Predicted emotion: {predicted_label}")

    print("\nProbabilities:")

    sorted_probabilities = sorted(
        probability_by_label.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    for label, probability in sorted_probabilities:
        print(f"  {label:>8}: {probability:.4f}")


if __name__ == "__main__":
    main()
