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
            padding = "max_lenght",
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