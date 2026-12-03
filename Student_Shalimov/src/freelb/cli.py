"""Команды обучения, оценки и сохранения результатов."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import math
import platform
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForMultipleChoice,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from .config import TrainingConfig
from .data import make_collator, prepare_data
from .training import FreeLBTrainer, evaluate, resolve_device, seed_everything, write_json


def load_model(config: TrainingConfig, source: str | None = None):
    model_source = source or config.model_name_or_path
    revision = config.model_revision if source is None else "main"
    hf_config = AutoConfig.from_pretrained(model_source, revision=revision)
    if hf_config.model_type not in {"bert", "roberta", "albert"}:
        raise ValueError("The CLI supports BERT, RoBERTa and ALBERT from the paper")
    hf_config.num_labels = config.num_labels
    for source_field, target_field in (
        ("hidden_dropout_prob", "hidden_dropout_prob"),
        ("attention_dropout_prob", "attention_probs_dropout_prob"),
        ("classifier_dropout", "classifier_dropout"),
    ):
        value = getattr(config, source_field)
        if value is not None:
            setattr(hf_config, target_field, value)
    if config.problem_type != "multiple_choice":
        hf_config.problem_type = (
            "regression" if config.problem_type == "regression" else "single_label_classification"
        )
    model_class = (
        AutoModelForMultipleChoice
        if config.problem_type == "multiple_choice"
        else AutoModelForSequenceClassification
    )
    model, loading = model_class.from_pretrained(
        model_source,
        config=hf_config,
        revision=revision,
        attn_implementation="eager",
        dtype=torch.float32,
        output_loading_info=True,
    )
    # A newly initialized task head is expected; missing encoder weights are not.
    prefix = model.base_model_prefix + "."
    missing_encoder = [key for key in loading["missing_keys"] if key.startswith(prefix)]
    if missing_encoder:
        raise ValueError(f"Checkpoint is missing encoder parameters: {missing_encoder[:5]}")
    return model


def run_training(
    config: TrainingConfig, resume: str | None = None, stop_after_updates: int | None = None
) -> dict:
    seed_everything(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name_or_path, revision=config.model_revision
    )
    model = load_model(config)
    data = prepare_data(config, tokenizer)
    trainer = FreeLBTrainer(model, config, tokenizer)
    result = trainer.fit(
        data.train,
        data.validation,
        collate_fn=make_collator(tokenizer, config.problem_type),
        data_metadata=data.metadata,
        resume_from=resume,
        stop_after_updates=stop_after_updates,
    )
    write_json(
        Path(config.output_dir) / "environment.json",
        {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("torch", "transformers", "datasets", "numpy", "scikit-learn")
            },
            "model_commit": getattr(model.config, "_commit_hash", None),
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
        },
    )
    return result


def run_evaluation(config: TrainingConfig, checkpoint: str) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = load_model(config, source=checkpoint)
    device = resolve_device(config.device)
    model.to(device)
    data = prepare_data(config, tokenizer)
    collator = make_collator(tokenizer, config.problem_type)
    metrics = {
        name: evaluate(
            model,
            DataLoader(split, batch_size=config.batch_size, collate_fn=collator),
            device,
            task=config.task,
            problem_type=config.problem_type,
        )
        for name, split in data.validation.items()
    }
    write_json(Path(checkpoint) / "evaluation.json", metrics)
    return metrics


def export_results(runs_dir: str = "outputs", destination: str = "results.csv") -> dict:
    """Collect saved run metrics. An incomplete last log line can still be in flight."""
    rows = []
    for directory in sorted(Path(runs_dir).glob("*")):
        if not directory.is_dir() or not (directory / "config.json").exists():
            continue
        config = TrainingConfig.load(directory / "config.json")
        if config.model_name_or_path.startswith("synthetic-"):
            continue
        last_train, last_validation = {}, {}
        log = directory / "metrics.jsonl"
        if log.exists():
            lines = log.read_text(encoding="utf-8").splitlines()
            for index, line in enumerate(lines):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    if index == len(lines) - 1:
                        break
                    raise
                if record.get("event") == "train":
                    last_train = record
                elif record.get("event") == "validation":
                    last_validation = record

        def read(name: str, base: Path = directory) -> dict:
            path = base / name
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

        summary, best, data = read("summary.json"), read("best_metrics.json"), read("data.json")
        total = config.max_updates
        if total is None and "train_rows" in data:
            batches = math.ceil(data["train_rows"] / config.batch_size)
            total = config.epochs * math.ceil(batches / config.gradient_accumulation_steps)
        step = last_train.get("step", summary.get("global_step", 0))
        status = summary.get("status", "unfinished")
        if summary and step > summary.get("global_step", 0):
            status = "unfinished"
        metrics = last_validation.get("metrics", summary.get("final_metrics", {}))
        best_metric = summary.get("best_metric")
        if best:
            best_metric = best["metrics"][best["primary_split"]][best["selection_metric"]]
        for split, values in (metrics or {"": {}}).items():
            rows.append(
                {
                    "run": directory.name,
                    "model": config.model_name_or_path,
                    "task": config.task,
                    "status": status,
                    "step": step,
                    "total_steps": total,
                    "train_loss": last_train.get("loss"),
                    "validation_step": last_validation.get("step"),
                    "split": split,
                    "validation_loss": values.get("loss"),
                    "accuracy": values.get("accuracy"),
                    "f1": values.get("f1"),
                    "matthews_correlation": values.get("matthews_correlation"),
                    "pearson": values.get("pearson"),
                    "spearman": values.get("spearman"),
                    "best_step": best.get("step", summary.get("best_step")),
                    "best_metric": best_metric,
                }
            )
    columns = [
        "run",
        "model",
        "task",
        "status",
        "step",
        "total_steps",
        "train_loss",
        "validation_step",
        "split",
        "validation_loss",
        "accuracy",
        "f1",
        "matthews_correlation",
        "pearson",
        "spearman",
        "best_step",
        "best_metric",
    ]
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return {"file": str(target), "runs": len({row["run"] for row in rows})}


def main() -> None:
    parser = argparse.ArgumentParser(description="FreeLB fine-tuning, arXiv:1909.11764")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Fine-tune with FreeLB")
    train.add_argument("--config", required=True)
    train.add_argument("--resume", help="Path to this run's last.pt")
    train.add_argument(
        "--stop-after-updates",
        type=int,
        help="Stop safely without changing the configured LR schedule",
    )
    evaluation = commands.add_parser("evaluate", help="Evaluate an exported model on validation")
    evaluation.add_argument("--config", required=True)
    evaluation.add_argument("--checkpoint", required=True)
    results = commands.add_parser("results", help="Collect saved results into a CSV file")
    results.add_argument("--runs-dir", default="outputs")
    results.add_argument("--output", default="results.csv")
    args = parser.parse_args()
    if args.command == "results":
        result = export_results(args.runs_dir, args.output)
    else:
        config = TrainingConfig.load(args.config)
        if args.command == "train":
            result = run_training(config, args.resume, args.stop_after_updates)
        else:
            result = run_evaluation(config, args.checkpoint)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
