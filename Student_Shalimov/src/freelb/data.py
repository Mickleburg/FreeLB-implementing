"""GLUE and local labelled data for FreeLB fine-tuning."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from transformers import DataCollatorWithPadding, PreTrainedTokenizerBase

from .config import TrainingConfig

# Text fields, number of labels. STS-B uses one regression output.
GLUE_TASKS = {
    "cola": ("sentence", None, 2),
    "sst2": ("sentence", None, 2),
    "mrpc": ("sentence1", "sentence2", 2),
    "stsb": ("sentence1", "sentence2", 1),
    "qqp": ("question1", "question2", 2),
    "mnli": ("premise", "hypothesis", 3),
    "qnli": ("question", "sentence", 2),
    "rte": ("sentence1", "sentence2", 2),
    "wnli": ("sentence1", "sentence2", 2),
}


@dataclass
class PreparedData:
    train: Dataset
    validation: dict[str, Dataset]
    metadata: dict


class MultipleChoiceCollator:
    """Pad flattened choices, then restore [batch, choices, length]."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        num_choices = len(features[0]["input_ids"])
        if any(len(feature["input_ids"]) != num_choices for feature in features):
            raise ValueError(
                "All examples in a multiple-choice batch need the same number of choices"
            )
        flat = [
            {key: value[choice] for key, value in feature.items() if key != "labels"}
            for feature in features
            for choice in range(num_choices)
        ]
        padded = self.tokenizer.pad(flat, padding=True, return_tensors="pt")
        result = {
            key: value.reshape(len(features), num_choices, -1) for key, value in padded.items()
        }
        result["labels"] = torch.tensor(
            [feature["labels"] for feature in features], dtype=torch.long
        )
        return result


def make_collator(tokenizer: PreTrainedTokenizerBase, problem_type: str):
    if problem_type == "multiple_choice":
        return MultipleChoiceCollator(tokenizer)
    return DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")


def prepare_data(config: TrainingConfig, tokenizer: PreTrainedTokenizerBase) -> PreparedData:
    if not config.train_file and config.problem_type == "multiple_choice":
        raise ValueError("multiple_choice requires local train_file and validation_file")
    if config.train_file:
        files = {"train": config.train_file, "validation": config.validation_file}
        suffixes = {Path(path).suffix.lower() for path in files.values()}
        if not suffixes <= {".json", ".jsonl", ".csv"} or (
            ".csv" in suffixes and len(suffixes) > 1
        ):
            raise ValueError("Use JSON/JSONL files, or CSV for both local splits")
        dataset = load_dataset("csv" if ".csv" in suffixes else "json", data_files=files)
        first, second = "text", "text_pair"
        metadata = {
            "source": "local",
            "files": {
                split: {"path": path, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
                for split, path in files.items()
            },
        }
    else:
        if config.task not in GLUE_TASKS:
            raise ValueError(f"Unknown GLUE task {config.task!r}; use local files for custom tasks")
        first, second, num_labels = GLUE_TASKS[config.task]
        if config.num_labels != num_labels:
            raise ValueError(f"GLUE {config.task} requires num_labels={num_labels}")
        if (config.task == "stsb") != (config.problem_type == "regression"):
            raise ValueError("STS-B requires regression; other GLUE tasks require classification")
        dataset = load_dataset(config.dataset_name, config.task, revision=config.dataset_revision)
        metadata = {
            "source": config.dataset_name,
            "task": config.task,
            "requested_revision": config.dataset_revision,
        }

    validation_names = [name for name in dataset if name.startswith("validation")]
    if not validation_names or "train" not in dataset:
        raise ValueError("Dataset must contain train and at least one validation split")
    selected = ["train", *validation_names]
    metadata["splits"] = {
        name: {"rows": len(dataset[name]), "fingerprint": dataset[name]._fingerprint}
        for name in selected
    }
    if any(len(dataset[name]) == 0 for name in selected):
        raise ValueError("Training and validation splits must be nonempty")

    # Fast tokenizers mutate padding/truncation state during calls. Hash the
    # tokenization rules instead of the mutable object captured by Dataset.map.
    tokenizer_spec = {
        "class": type(tokenizer).__name__,
        "vocab": tokenizer.get_vocab(),
        "special_tokens": tokenizer.special_tokens_map,
        "padding_side": tokenizer.padding_side,
        "truncation_side": tokenizer.truncation_side,
        "do_lower_case": getattr(tokenizer, "do_lower_case", None),
    }
    if tokenizer.is_fast:
        backend = json.loads(tokenizer.backend_tokenizer.to_str())
        backend.pop("padding", None)
        backend.pop("truncation", None)
        tokenizer_spec["backend"] = backend
    pipeline = {
        "version": 1,
        "tokenizer": tokenizer_spec,
        "max_length": config.max_length,
        "problem_type": config.problem_type,
        "num_labels": config.num_labels,
        "text_fields": [first, second],
    }
    pipeline_hash = hashlib.sha256(json.dumps(pipeline, sort_keys=True).encode()).hexdigest()

    def tokenize(examples: dict) -> dict:
        if "label" not in examples:
            raise ValueError("Each record must have a numeric label field")
        labels = examples["label"]
        if config.problem_type == "multiple_choice":
            if not {"question", "choices"} <= examples.keys():
                raise ValueError("Multiple-choice records need question, choices and label")
            questions, answers, lengths = [], [], []
            for question, choices, label in zip(
                examples["question"], examples["choices"], labels, strict=True
            ):
                if not isinstance(choices, list) or len(choices) < 2:
                    raise ValueError("choices must be a list of at least two strings")
                if type(label) is not int or not 0 <= label < len(choices):
                    raise ValueError(
                        "Multiple-choice label must be a valid zero-based choice index"
                    )
                lengths.append(len(choices))
                questions.extend([question] * len(choices))
                answers.extend(choices)
            encoded = tokenizer(questions, answers, truncation=True, max_length=config.max_length)
            result = {key: [] for key in encoded}
            start = 0
            for count in lengths:
                for key, values in encoded.items():
                    result[key].append(values[start : start + count])
                start += count
        else:
            if first not in examples:
                raise ValueError(f"Missing text field {first!r}")
            pair = examples.get(second) if second else None
            result = dict(
                tokenizer(examples[first], pair, truncation=True, max_length=config.max_length)
            )
            if config.problem_type == "classification":
                if any(
                    type(label) is not int or not 0 <= label < config.num_labels for label in labels
                ):
                    raise ValueError("Classification labels must be integers in [0, num_labels)")
            else:
                labels = [float(label) for label in labels]
                if not all(torch.isfinite(torch.tensor(labels))):
                    raise ValueError("Regression labels must be finite numbers")
        result["labels"] = labels
        return result

    encoded = {
        name: dataset[name].map(
            tokenize,
            batched=True,
            remove_columns=dataset[name].column_names,
            new_fingerprint=hashlib.sha256(
                f"{dataset[name]._fingerprint}:{pipeline_hash}".encode()
            ).hexdigest(),
            desc=f"Tokenizing {name}",
        )
        for name in selected
    }
    metadata["tokenized_fingerprints"] = {name: data._fingerprint for name, data in encoded.items()}
    return PreparedData(
        train=encoded["train"],
        validation={name: encoded[name] for name in validation_names},
        metadata=metadata,
    )
