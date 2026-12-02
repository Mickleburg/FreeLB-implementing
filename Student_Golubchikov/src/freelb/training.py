"""FreeLB training, task metrics and checkpoints."""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections.abc import Callable, Iterable, Mapping
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from transformers import get_linear_schedule_with_warmup

from .algorithm import FreeLB
from .config import FreeLBConfig, TrainingConfig
from .token_mlp import TokenMLP


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Resume requires the same number of CUDA devices")
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def save_checkpoint(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def task_metrics(labels: np.ndarray, logits: np.ndarray, task: str, problem_type: str) -> dict:
    if problem_type == "regression":
        predictions = logits.reshape(-1)
        # Undefined correlation is explicitly represented as zero for checkpoint selection.
        if len(labels) < 2 or np.ptp(labels) == 0 or np.ptp(predictions) == 0:
            pearson = spearman = 0.0
        else:
            pearson = float(pearsonr(labels, predictions).statistic)
            spearman = float(spearmanr(labels, predictions).statistic)
        return {
            "pearson": pearson,
            "spearman": spearman,
            "mse": float(np.mean((labels - predictions) ** 2)),
        }
    predictions = logits.argmax(axis=-1)
    metrics = {"accuracy": float(accuracy_score(labels, predictions))}
    if task == "cola":
        metrics["matthews_correlation"] = float(matthews_corrcoef(labels, predictions))
    if task in {"mrpc", "qqp"}:
        metrics["f1"] = float(f1_score(labels, predictions, zero_division=0))
    return metrics


def selection_metric(task: str, problem_type: str) -> str:
    if problem_type == "regression":
        return "pearson"
    return "matthews_correlation" if task == "cola" else "accuracy"


def evaluate(
    model: nn.Module,
    batches: Iterable[Mapping[str, Tensor]],
    device: torch.device,
    *,
    task: str,
    problem_type: str,
) -> dict:
    was_training = model.training
    labels, logits = [], []
    total_loss, examples = 0.0, 0
    model.eval()
    try:
        with torch.no_grad():
            for batch in batches:
                inputs = {key: value.to(device) for key, value in batch.items()}
                output = model(**inputs)
                if not torch.isfinite(output.loss) or not torch.isfinite(output.logits).all():
                    raise FloatingPointError("Non-finite validation loss or logits")
                count = inputs["labels"].shape[0]
                total_loss += float(output.loss) * count
                examples += count
                labels.append(inputs["labels"].cpu().numpy())
                logits.append(output.logits.cpu().numpy())
    finally:
        model.train(was_training)
    if not examples:
        raise ValueError("Validation data must be nonempty")
    metrics = task_metrics(np.concatenate(labels), np.concatenate(logits), task, problem_type)
    return {"loss": total_loss / examples, **metrics, "examples": examples}


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Only CPU and CUDA are supported")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return device


class FreeLBTrainer:
    def __init__(self, model: nn.Module, config: TrainingConfig, tokenizer=None) -> None:
        self.config = config
        self.device = resolve_device(config.device)
        self.model = model.to(self.device)
        print("TRAIN DEVICE:", self.device, flush=True)
        print("MODEL DEVICE:", next(self.model.parameters()).device, flush=True)
        if self.device.type == "cuda":
            print("GPU:", torch.cuda.get_device_name(self.device), flush=True)
        self.tokenizer = tokenizer
        self.controller = None
        self.controller_optimizer = None
        if config.freelb.token_mlp:
            # Keep the BERT/dropout/perturbation RNG stream identical to the baseline.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(config.seed)
                self.controller = TokenMLP(config.freelb.mlp_hidden_size)
            self.controller.to(self.device)
        self.algorithm = FreeLB(config.freelb, self.controller)
        self.global_step = 0
        self.best_metric: float | None = None
        self.best_step: int | None = None
        self.epoch = 0
        self.next_batch = 0
        self.last_eval_step = -1

    def _loader(
        self, data: Dataset, collate_fn: Callable | None, *, epoch: int = 0, shuffle: bool = False
    ) -> DataLoader:
        # A separate generator avoids consuming the dropout/perturbation RNG stream.
        return DataLoader(
            data,
            batch_size=self.config.batch_size,
            shuffle=shuffle,
            collate_fn=collate_fn,
            num_workers=0,
            generator=torch.Generator().manual_seed(self.config.seed + epoch),
        )

    def _export(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(directory)
        if self.controller is not None:
            save_checkpoint(directory / "token_mlp.pt", {
                "config": self.config.to_dict()["freelb"],
                "state_dict": self.controller.state_dict(),
            })
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(directory)

    def _checkpoint(self, directory: Path, data_signature: dict) -> None:
        self._flush_logs(directory)
        save_checkpoint(
            directory / "last.pt",
            {
                "version": 1,
                "config": self.config.to_dict(),
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "token_mlp": self.controller.state_dict() if self.controller is not None else None,
                "token_mlp_optimizer": (
                    self.controller_optimizer.state_dict()
                    if self.controller_optimizer is not None else None
                ),
                "rng": rng_state(),
                "epoch": self.epoch,
                "next_batch": self.next_batch,
                "global_step": self.global_step,
                "best_metric": self.best_metric,
                "best_step": self.best_step,
                "last_eval_step": self.last_eval_step,
                "data_signature": data_signature,
            },
        )

    def _resume(self, path: str | Path, signature: dict) -> None:
        # last.pt includes Python/NumPy RNG states; only load your own training checkpoints.
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state.get("version") != 1:
            raise ValueError("Unsupported training checkpoint version")
        saved_config = dict(state["config"])
        # Fill new optional defaults for checkpoints from the previous experiments.
        saved_config["freelb"] = FreeLBConfig(**saved_config.get("freelb", {}))
        saved_config = TrainingConfig(**saved_config).to_dict()
        current_config = self.config.to_dict()
        saved_config.pop("output_dir", None)
        current_config.pop("output_dir", None)
        if saved_config != current_config:
            raise ValueError("Resume requires the same configuration, including scheduler horizon")
        if state["data_signature"] != signature:
            raise ValueError("Training/validation data differs from the saved checkpoint")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if self.controller is not None:
            if state.get("token_mlp") is None or state.get("token_mlp_optimizer") is None:
                raise ValueError("MLP resume requires its weights and optimizer state")
            self.controller.load_state_dict(state["token_mlp"])
            self.controller_optimizer.load_state_dict(state["token_mlp_optimizer"])
        for name in (
            "epoch",
            "next_batch",
            "global_step",
            "best_metric",
            "best_step",
            "last_eval_step",
        ):
            setattr(self, name, state[name])
        restore_rng(state["rng"])

    def _evaluate(
        self, validation: Mapping[str, Dataset], collate_fn: Callable | None, directory: Path
    ) -> dict:
        metrics = {
            name: evaluate(
                self.model,
                self._loader(data, collate_fn),
                self.device,
                task=self.config.task,
                problem_type=self.config.problem_type,
            )
            for name, data in validation.items()
        }
        primary = "validation_matched" if "validation_matched" in metrics else next(iter(metrics))
        metric_name = selection_metric(self.config.task, self.config.problem_type)
        score = metrics[primary][metric_name]
        if self.best_metric is None or score > self.best_metric:
            self.best_metric, self.best_step = score, self.global_step
            self._export(directory / "best")
            write_json(
                directory / "best_metrics.json",
                {
                    "step": self.global_step,
                    "primary_split": primary,
                    "selection_metric": metric_name,
                    "metrics": metrics,
                },
            )
        self.last_eval_step = self.global_step
        self._log(directory, {"event": "validation", "step": self.global_step, "metrics": metrics})
        return metrics

    @staticmethod
    def _flush_logs(directory: Path) -> None:
        pending = getattr(FreeLBTrainer, "_pending_logs", {}).get(str(directory), [])
        if pending:
            with (directory / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                handle.write("\n".join(pending) + "\n")
            pending.clear()

    @staticmethod
    def _log(directory: Path, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False, allow_nan=False)
        if not hasattr(FreeLBTrainer, "_pending_logs"):
            FreeLBTrainer._pending_logs = {}
        pending = FreeLBTrainer._pending_logs.setdefault(str(directory), [])
        pending.append(line)
        if len(pending) >= 100 or record["event"] == "validation":
            FreeLBTrainer._flush_logs(directory)
        print(line, flush=True)

    def fit(
        self,
        train_data: Dataset,
        validation: Mapping[str, Dataset],
        *,
        collate_fn: Callable | None = None,
        data_metadata: dict | None = None,
        resume_from: str | Path | None = None,
        stop_after_updates: int | None = None,
    ) -> dict:
        """Train FreeLB; optional stop_after_updates preserves the original LR horizon.

        Checkpoints are taken only between complete accumulation windows, so they
        do not need partial gradients. Resume is reproducible on the same backend
        with deterministic datasets/collators and kernels.
        """
        cfg = self.config
        if (
            not len(train_data)
            or not validation
            or any(not len(data) for data in validation.values())
        ):
            raise ValueError("Provide nonempty training and validation datasets")
        if stop_after_updates is not None and stop_after_updates < 1:
            raise ValueError("stop_after_updates must be positive")
        directory = Path(cfg.output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        if resume_from is None and any(directory.iterdir()):
            raise FileExistsError(
                f"Output directory {directory} is not empty; resume or choose a new one"
            )
        signature = {
            "train_rows": len(train_data),
            "validation_rows": {name: len(data) for name, data in validation.items()},
            "metadata": data_metadata or {},
        }
        batches_per_epoch = math.ceil(len(train_data) / cfg.batch_size)
        updates_per_epoch = math.ceil(batches_per_epoch / cfg.gradient_accumulation_steps)
        total_updates = cfg.max_updates or (updates_per_epoch * cfg.epochs)
        total_epochs = max(cfg.epochs, math.ceil(total_updates / updates_per_epoch))
        decay, no_decay = [], []
        for name, parameter in self.model.named_parameters():
            if parameter.requires_grad:
                (no_decay if parameter.ndim < 2 or name.endswith("bias") else decay).append(
                    parameter
                )
        self.optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": cfg.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=cfg.learning_rate,
            eps=cfg.adam_epsilon,
        )
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=int(total_updates * cfg.warmup_ratio),
            num_training_steps=total_updates,
        )
        if self.controller is not None:
            self.controller_optimizer = torch.optim.Adam(
                self.controller.parameters(), lr=cfg.freelb.mlp_learning_rate
            )
        if resume_from is not None:
            self._resume(resume_from, signature)
        else:
            write_json(directory / "config.json", cfg.to_dict())
        write_json(directory / "data.json", signature)
        self.model.train()
        print(json.dumps({"event": "start", "step": self.global_step,
                          "total_updates": total_updates}), flush=True)
        started = time.perf_counter()
        metrics = {}
        limit = min(total_updates, stop_after_updates or total_updates)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        while self.epoch < total_epochs and self.global_step < limit:
            loader = self._loader(train_data, collate_fn, epoch=self.epoch, shuffle=True)
            iterator = islice(iter(loader), self.next_batch, None)
            while self.next_batch < batches_per_epoch and self.global_step < limit:
                window = list(islice(iterator, cfg.gradient_accumulation_steps))
                if not window:
                    raise RuntimeError("DataLoader yielded fewer batches than expected")
                window_examples = sum(batch["labels"].shape[0] for batch in window)
                self.optimizer.zero_grad(set_to_none=True)
                if self.controller_optimizer is not None:
                    self.controller_optimizer.zero_grad(set_to_none=True)
                loss, ratios, norm, step_losses = 0.0, [], 0.0, []
                for batch in window:
                    inputs = {key: value.to(self.device) for key, value in batch.items()}
                    weight = inputs["labels"].shape[0] / window_examples
                    result = self.algorithm.backward(self.model, inputs, loss_weight=weight)
                    loss += result.loss * weight
                    ratios.append(result.delta_to_embedding_ratio)
                    norm = max(norm, *result.delta_norms)
                    step_losses.append(result.step_losses)
                # error_if_nonfinite catches corruption before any parameter update.
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    cfg.max_grad_norm if cfg.max_grad_norm else float("inf"),
                    error_if_nonfinite=True,
                )
                mlp_grad_norm = None
                if self.controller is not None:
                    mlp_grad_norm = float(torch.nn.utils.clip_grad_norm_(
                        self.controller.parameters(), cfg.freelb.mlp_max_grad_norm,
                        error_if_nonfinite=True,
                    ))
                learning_rate = self.optimizer.param_groups[0]["lr"]
                self.optimizer.step()
                if self.controller_optimizer is not None:
                    self.controller_optimizer.step()
                self.scheduler.step()
                self.global_step += 1
                self.next_batch += len(window)
                self._log(
                    directory,
                    {
                        "event": "train",
                        "step": self.global_step,
                        "epoch": self.epoch,
                        "loss": loss,
                        "step_losses": step_losses,
                        "learning_rate": learning_rate,
                        "gradient_norm": float(grad_norm),
                        "mlp_gradient_norm": mlp_grad_norm,
                        "max_delta_norm": norm,
                        "mean_delta_embedding_ratio": sum(ratios) / len(ratios),
                        "examples": window_examples,
                        "forward_backward_passes": len(window) * cfg.freelb.num_forwards,
                    },
                )
                epoch_end = self.next_batch == batches_per_epoch
                should_evaluate = epoch_end or (
                    cfg.eval_every_updates > 0 and self.global_step % cfg.eval_every_updates == 0
                )
                if should_evaluate:
                    metrics = self._evaluate(validation, collate_fn, directory)
                if epoch_end:
                    self.epoch += 1
                    self.next_batch = 0
                if epoch_end or (
                    cfg.save_every_updates > 0 and self.global_step % cfg.save_every_updates == 0
                ):
                    self._checkpoint(directory, signature)
                if epoch_end:
                    break

        # A deliberate temporary stop must not change the evaluation/checkpoint-selection
        # protocol. On final completion, evaluate the final state even in a partial epoch.
        completed = self.global_step >= total_updates
        if completed and self.last_eval_step != self.global_step:
            metrics = self._evaluate(validation, collate_fn, directory)
        elif completed and not metrics:
            # Resuming an already completed run still returns its final metrics.
            metrics = {
                name: evaluate(
                    self.model,
                    self._loader(data, collate_fn),
                    self.device,
                    task=cfg.task,
                    problem_type=cfg.problem_type,
                )
                for name, data in validation.items()
            }
        self._checkpoint(directory, signature)
        self._export(directory / "model")
        summary = {
            "status": "completed" if completed else "stopped",
            "global_step": self.global_step,
            "total_updates": total_updates,
            "best_metric": self.best_metric,
            "best_step": self.best_step,
            "final_metrics": metrics,
            "elapsed_seconds_this_session": time.perf_counter() - started,
            "device": str(self.device),
            "peak_cuda_memory_bytes": (
                torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else None
            ),
        }
        write_json(directory / "summary.json", summary)
        return summary
