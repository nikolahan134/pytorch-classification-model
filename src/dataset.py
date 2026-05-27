from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
from datasets import DatasetDict, load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerBase


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from config import TrainingConfig

class EmotionTextDataset(Dataset):
    def __init__(self,
    hf_dataset:Any,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int) -> None:
        self.hf_dataset = hf_dataset
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self) -> int:
        return len(self.hf_dataset)

    def __getitem__(self, index:int) -> dict[str, torch.Tensor | str]:
        item = self.hf_dataset[index]

        text = item["text"]
        label = item["label"]

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding = "max_length",
            truncation = True,
            return_attention_mask= True,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype= torch.long),
            "text": text
        }


def load_emotion_dataset(config: TrainingConfig) -> Dataset:
    dataset = load_dataset(
        config.dataset_name,
        config.dataset_config_name
    )

    return dataset
    
def create_dataloader(
    hf_split: Any,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    batch_size: int,
    shuffle: bool,
    num_workers: int
) -> Dataset:
    torch_dataset = EmotionTextDataset(
        hf_dataset=hf_split,
        tokenizer=tokenizer,
        max_length=max_length
    )

    return DataLoader(
        dataset=torch_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers
    )

def get_dataloaders(
    config: TrainingConfig,
    tokenizer: PreTrainedTokenizerBase
) -> dict[str, DataLoader]:

    dataset = load_emotion_dataset(config)

    train_loader = create_dataloader(
        hf_split=dataset["train"],
        tokenizer=tokenizer,
        max_length=config.max_length,
        batch_size=config.train_batch_size,
        shuffle = True,
        num_workers=config.num_workers
    )

    validation_loader = create_dataloader(
        hf_split=dataset["validation"],
        tokenizer=tokenizer,
        max_length=config.max_length,
        batch_size=config.eval_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )

    test_loader = create_dataloader(
        hf_split=dataset["test"],
        tokenizer=tokenizer,
        max_length=config.max_length,
        batch_size=config.eval_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )

    return {
        "train": train_loader,
        "validation": validation_loader,
        "test": test_loader,
    }

def get_dataloader_for_split(
        config: TrainingConfig,
        tokenizer: PreTrainedTokenizerBase,
        split_name: str,
) -> DataLoader:
    """
    Build a DataLoader for one split.

    This is useful for evaluation, where we only need the test split.
    """
    dataset = load_emotion_dataset(config)

    if split_name not in dataset:
        available_splits = ", ".join(dataset.keys())
        raise ValueError(
            f"Unknown split '{split_name}'. Available splits: {available_splits}"
        )

    batch_size = (
        config.train_batch_size
        if split_name == "train"
        else config.eval_batch_size
    )

    return create_dataloader(
        hf_split=dataset[split_name],
        tokenizer=tokenizer,
        max_length=config.max_length,
        batch_size=batch_size,
        shuffle=(split_name == "train"),
        num_workers=config.num_workers,
    )
