"""Explicit configuration: K counts loss evaluations, not extra ascent steps."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class FreeLBConfig:
    num_forwards: int = 3
    step_size: float = 0.03
    init_magnitude: float = 0.05
    max_norm: float | None = 0.2
    # Legacy author code does not project delta_0. Opt in explicitly for legacy configs.
    project_initial: bool = True
    token_power: float = 0.0  # Student_Golubchikov: 0 = baseline, 1 = token norm

    token_mlp: bool = False
    mlp_hidden_size: int = 16
    mlp_learning_rate: float = 1e-3
    mlp_max_grad_norm: float = 1.0

    def __post_init__(self) -> None:
        if type(self.token_mlp) is not bool:
            raise ValueError("token_mlp must be a boolean")
        if type(self.mlp_hidden_size) is not int or self.mlp_hidden_size < 1:
            raise ValueError("mlp_hidden_size must be a positive integer")
        for name in ("mlp_learning_rate", "mlp_max_grad_norm"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.token_mlp and (self.num_forwards < 2 or self.step_size <= 0):
            raise ValueError("token_mlp requires num_forwards >= 2 and step_size > 0")
        if self.token_mlp and self.token_power != 0:
            raise ValueError("token_mlp replaces token_power; set token_power=0")
        if type(self.num_forwards) is not int or self.num_forwards < 1:
            raise ValueError("num_forwards must be an integer >= 1 (total forward/backward passes)")
        for name in ("step_size", "init_magnitude", "max_norm"):
            value = getattr(self, name)
            if value is None and name == "max_norm":
                continue
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0")
        if (
            isinstance(self.token_power, bool)
            or not isinstance(self.token_power, (int, float))
            or not math.isfinite(self.token_power)
            or self.token_power < 0
        ):
            raise ValueError("token_power must be finite and >= 0")
        if type(self.project_initial) is not bool:
            raise ValueError("project_initial must be a boolean")


@dataclass(frozen=True)
class TrainingConfig:
    model_name_or_path: str = "google-bert/bert-base-uncased"
    model_revision: str = "main"
    task: str = "sst2"
    dataset_name: str = "nyu-mll/glue"
    dataset_revision: str = "main"
    train_file: str | None = None
    validation_file: str | None = None
    problem_type: str = "classification"  # classification, regression, multiple_choice
    num_labels: int = 2
    hidden_dropout_prob: float | None = None
    attention_dropout_prob: float | None = None
    classifier_dropout: float | None = None
    max_length: int = 128
    output_dir: str = "outputs/freelb-sst2"
    epochs: int = 3
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    adam_epsilon: float = 1e-8
    warmup_ratio: float = 0.06
    max_grad_norm: float = 1.0
    seed: int = 42
    device: str = "auto"
    eval_every_updates: int = 0  # 0 evaluates at the end of each epoch
    save_every_updates: int = 100
    max_updates: int | None = None  # scheduler horizon; also stops the run
    freelb: FreeLBConfig = field(default_factory=FreeLBConfig)

    def __post_init__(self) -> None:
        for name in ("hidden_dropout_prob", "attention_dropout_prob", "classifier_dropout"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or not 0 <= value < 1):
                raise ValueError(f"{name} must be null or a probability in [0, 1)")
        if self.problem_type not in {"classification", "regression", "multiple_choice"}:
            raise ValueError("problem_type must be classification, regression or multiple_choice")
        for name in (
            "epochs",
            "batch_size",
            "gradient_accumulation_steps",
            "max_length",
            "num_labels",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be an integer >= 1")
        for name in ("eval_every_updates", "save_every_updates", "seed"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be an integer >= 0")
        if self.max_updates is not None and (
            type(self.max_updates) is not int or self.max_updates < 1
        ):
            raise ValueError("max_updates must be null or an integer >= 1")
        for name in (
            "learning_rate",
            "weight_decay",
            "adam_epsilon",
            "max_grad_norm",
            "warmup_ratio",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0")
        if self.learning_rate == 0 or self.adam_epsilon == 0:
            raise ValueError("learning_rate and adam_epsilon must be positive")
        if self.warmup_ratio > 1:
            raise ValueError("warmup_ratio must be <= 1")
        if bool(self.train_file) != bool(self.validation_file):
            raise ValueError("train_file and validation_file must be specified together")
        if self.problem_type == "regression" and self.num_labels != 1:
            raise ValueError("regression requires num_labels=1")
        if self.problem_type == "classification" and self.num_labels < 2:
            raise ValueError("classification requires num_labels >= 2")

    @classmethod
    def load(cls, path: str | Path) -> TrainingConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["freelb"] = FreeLBConfig(**data.get("freelb", {}))
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)
