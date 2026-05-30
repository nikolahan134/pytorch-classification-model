from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from config import TrainingConfig 

class ClassificationHead(nn.Module):
    def __init__(
        self,
        input_dim:int,
        hidden_dims:list[int],
        num_labels: int,
        dropout: float,
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        previous_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(previous_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            previous_dim = hidden_dim
        
        layers.append(nn.Linear(previous_dim, num_labels))
        self.network= nn.Sequential(*layers)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.network(embeddings)

class EmotionClassifier(nn.Module):
    def __init__(
        self,
        config: TrainingConfig,
        local_files_only: bool = False,
    ) -> None:
        super().__init__()

        self.config = config

        self.transformer = AutoModel.from_pretrained(
            config.pretrained_model_name,
            local_files_only=local_files_only,
        )

        transformer_hidden_size = self.transformer.config.hidden_size

        self.classifier = ClassificationHead(
            input_dim = transformer_hidden_size,
            hidden_dims = config.hidden_dims,
            num_labels=config.num_labels,
            dropout=config.dropout,
        )

        if config.freeze_transformer:
            self.freeze_transformer()

    def freeze_transformer(self) -> None:
        for parameter in self.transformer.parameters():
            parameter.requires_grad = False

    @staticmethod
    def mean_pooling(
        last_hidden_state: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Convert token embeddings into one sentence embedding.

        last_hidden_state shape:
            [batch_size, sequence_length, hidden_size]

        attention_mask shape:
            [batch_size, sequence_length]

        output shape:
            [batch_size, hidden_size]
        """

        mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)

        summed_embeddings= torch.sum(last_hidden_state * mask, dim=1)
        
        token_counts = torch.sum(mask, dim=1).clamp(min=1e-9)

        sentence_embedding = summed_embeddings / token_counts

        return sentence_embedding

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Run a forward pass.

        Returns logits with shape:
            [batch_size, num_labels]
        """
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        sentence_embedding = self.mean_pooling(
            last_hidden_state=outputs.last_hidden_state,
            attention_mask=attention_mask,
        )

        logits = self.classifier(sentence_embedding)

        return logits
