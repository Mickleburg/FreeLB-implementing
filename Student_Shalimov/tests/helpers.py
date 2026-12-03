"""Small models and datasets for offline tests."""

from __future__ import annotations

import torch
from torch.utils.data import Dataset
from transformers import (
    AlbertConfig,
    AutoModelForMultipleChoice,
    AutoModelForSequenceClassification,
    BertConfig,
    RobertaConfig,
)


def tiny_model(model_type: str = "bert", problem_type: str = "classification"):
    common = {
        "vocab_size": 48,
        "hidden_size": 24,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "intermediate_size": 32,
        "max_position_embeddings": 32,
        "num_labels": 1 if problem_type == "regression" else 2,
        "hidden_dropout_prob": 0.2,
        "attention_probs_dropout_prob": 0.2,
    }
    if model_type == "bert":
        config = BertConfig(**common, pad_token_id=0)
    elif model_type == "roberta":
        config = RobertaConfig(**common, pad_token_id=1, bos_token_id=0, eos_token_id=2)
    elif model_type == "albert":
        config = AlbertConfig(**common, embedding_size=12, num_hidden_groups=1, pad_token_id=0)
    else:
        raise ValueError(f"Unknown tiny model type: {model_type}")
    if problem_type == "regression":
        config.problem_type = "regression"
    config._attn_implementation = "eager"
    model_class = (
        AutoModelForMultipleChoice
        if problem_type == "multiple_choice"
        else AutoModelForSequenceClassification
    )
    return model_class.from_config(config, attn_implementation="eager")


class SyntheticDataset(Dataset):
    def __init__(
        self,
        count: int = 9,
        *,
        pad_token_id: int = 0,
        problem_type: str = "classification",
        seed: int = 19,
    ) -> None:
        generator = torch.Generator().manual_seed(seed)
        shape = (count, 3, 8) if problem_type == "multiple_choice" else (count, 8)
        self.ids = torch.randint(5, 48, shape, generator=generator)
        self.ids[..., -2:] = pad_token_id
        self.mask = self.ids.ne(pad_token_id).long()
        self.labels = torch.arange(count) % (3 if problem_type == "multiple_choice" else 2)
        if problem_type == "regression":
            self.labels = self.labels.float() * 0.75

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict:
        return {
            "input_ids": self.ids[index],
            "attention_mask": self.mask[index],
            "labels": self.labels[index],
        }
