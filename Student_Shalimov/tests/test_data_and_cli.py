import csv
import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizerFast

from freelb import FreeLB, FreeLBConfig
from freelb.cli import export_results, load_model, run_evaluation, run_training
from freelb.config import TrainingConfig
from freelb.data import make_collator, prepare_data
from freelb.training import evaluate, task_metrics

from .helpers import SyntheticDataset, tiny_model


@pytest.fixture
def local_model(tmp_path):
    path = tmp_path / "pretrained"
    path.mkdir()
    vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "good", "bad", "film", "a", "b"]
    vocabulary.extend([f"word{i}" for i in range(38)])
    (path / "vocab.txt").write_text("\n".join(vocabulary), encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(path / "vocab.txt"))
    tokenizer.save_pretrained(path)
    tiny_model().save_pretrained(path)
    return path, tokenizer


def write_rows(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


@pytest.mark.parametrize("problem_type", ["classification", "regression", "multiple_choice"])
def test_local_jsonl_tokenizer_collator_and_algorithm(tmp_path, local_model, problem_type):
    path, tokenizer = local_model
    if problem_type == "multiple_choice":
        rows = [
            {"question": "good film", "choices": ["a", "bad film", "good film"], "label": 2},
            {"question": "bad", "choices": ["bad", "b", "good"], "label": 0},
        ]
    else:
        rows = [
            {"text": "good film", "text_pair": "good", "label": 1},
            {"text": "bad", "text_pair": "bad film", "label": 0},
        ]
    train_file, val_file = tmp_path / "train.jsonl", tmp_path / "validation.jsonl"
    write_rows(train_file, rows)
    write_rows(val_file, rows)
    config = TrainingConfig(
        model_name_or_path=str(path),
        train_file=str(train_file),
        validation_file=str(val_file),
        problem_type=problem_type,
        num_labels=1 if problem_type == "regression" else 2,
        max_length=16,
        task="custom",
    )
    data = prepare_data(config, tokenizer)
    collator = make_collator(tokenizer, problem_type)
    batch = next(iter(DataLoader(data.train, batch_size=2, collate_fn=collator)))
    assert batch["input_ids"].ndim == (3 if problem_type == "multiple_choice" else 2)
    if problem_type == "regression":
        assert batch["labels"].is_floating_point()
    model = tiny_model(problem_type=problem_type).train()
    result = FreeLB(FreeLBConfig(2, 0.01, 0.01, 0.05)).backward(model, batch)
    assert np.isfinite(result.loss)
    assert "sha256" in data.metadata["files"]["train"]


def test_full_local_training_reload_and_evaluation(tmp_path, local_model):
    path, _ = local_model
    rows = [
        {"text": "good film", "label": 1},
        {"text": "bad film", "label": 0},
        {"text": "good", "label": 1},
    ]
    train_file, val_file = tmp_path / "train.jsonl", tmp_path / "validation.jsonl"
    write_rows(train_file, rows)
    write_rows(val_file, rows)
    config = TrainingConfig(
        model_name_or_path=str(path),
        train_file=str(train_file),
        validation_file=str(val_file),
        task="custom",
        output_dir=str(tmp_path / "output"),
        epochs=1,
        batch_size=2,
        max_updates=1,
        max_length=16,
        device="cpu",
    )
    summary = run_training(config)
    assert summary["status"] == "completed"
    evaluation = run_evaluation(config, str(tmp_path / "output" / "model"))
    assert evaluation == summary["final_metrics"]
    assert (tmp_path / "output" / "model" / "evaluation.json").exists()
    assert (tmp_path / "output" / "best" / "tokenizer_config.json").exists()
    environment = json.loads((tmp_path / "output" / "environment.json").read_text())
    assert "torch" in environment["packages"]


def test_missing_encoder_weights_are_rejected(tmp_path, local_model):
    path, _ = local_model
    from safetensors.torch import load_file, save_file

    weights = load_file(path / "model.safetensors")
    del weights["bert.embeddings.word_embeddings.weight"]
    save_file(weights, path / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(ValueError, match="missing encoder"):
        load_model(TrainingConfig(model_name_or_path=str(path)))


def test_metrics_and_evaluation_restore_training_mode():
    labels = np.array([0, 1, 1, 0])
    logits = np.array([[2, 0], [0, 2], [0, 3], [1, 0]])
    assert task_metrics(labels, logits, "cola", "classification")["matthews_correlation"] == 1
    assert task_metrics(labels, logits, "mrpc", "classification")["f1"] == 1
    regression = task_metrics(
        np.array([0.0, 1.0, 2.0]), np.array([[0.0], [1.0], [2.0]]), "stsb", "regression"
    )
    assert regression["pearson"] == pytest.approx(1)
    assert regression["mse"] == 0
    model = tiny_model().train()
    result = evaluate(
        model,
        DataLoader(SyntheticDataset(3), batch_size=2),
        torch.device("cpu"),
        task="custom",
        problem_type="classification",
    )
    assert model.training
    assert result["examples"] == 3


def test_invalid_labels_and_task_configuration_rejected(tmp_path, local_model):
    path, tokenizer = local_model
    config = TrainingConfig(model_name_or_path=str(path), task="mnli")
    with pytest.raises(ValueError, match="num_labels=3"):
        prepare_data(config, tokenizer)
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    write_rows(train, [{"text": "bad", "label": -1}])
    write_rows(val, [{"text": "bad", "label": 0}])
    with pytest.raises(ValueError, match="Classification labels"):
        prepare_data(
            replace(config, task="custom", train_file=str(train), validation_file=str(val)),
            tokenizer,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_forwards": 0},
        {"step_size": -1},
        {"max_norm": float("nan")},
        {"init_magnitude": float("inf")},
        {"project_initial": "false"},
    ],
)
def test_invalid_algorithm_config(kwargs):
    with pytest.raises(ValueError):
        FreeLBConfig(**kwargs)


@pytest.mark.parametrize(
    "task", ["cola", "sst2", "mrpc", "stsb", "qqp", "mnli", "qnli", "rte", "wnli"]
)
def test_glue_field_mapping_and_validation_splits(task, local_model, monkeypatch):
    from datasets import Dataset, DatasetDict

    from freelb.data import GLUE_TASKS

    path, tokenizer = local_model
    first, second, num_labels = GLUE_TASKS[task]
    columns = {first: ["good film", "bad film"], "label": [0, 1]}
    if task == "stsb":
        columns["label"] = [0.2, 1.8]
    if second:
        columns[second] = ["good", "bad"]
    split = Dataset.from_dict(columns)
    dataset = DatasetDict({"train": split})
    names = ["validation_matched", "validation_mismatched"] if task == "mnli" else ["validation"]
    for name in names:
        dataset[name] = split

    def fake_load(name, dataset_task, revision):
        assert name == "nyu-mll/glue" and dataset_task == task and revision == "main"
        return dataset

    monkeypatch.setattr("freelb.data.load_dataset", fake_load)
    config = TrainingConfig(
        model_name_or_path=str(path),
        task=task,
        num_labels=num_labels,
        problem_type="regression" if task == "stsb" else "classification",
    )
    result = prepare_data(config, tokenizer)
    assert len(result.train) == 2
    assert set(result.validation) == set(names)


def test_configured_dropout_overrides_are_applied(local_model):
    path, _ = local_model
    model = load_model(
        TrainingConfig(
            model_name_or_path=str(path), hidden_dropout_prob=0.15, attention_dropout_prob=0.05
        )
    )
    assert model.bert.embeddings.dropout.p == 0.15
    assert model.bert.encoder.layer[0].attention.self.dropout.p == 0.05


def test_tokenization_fingerprints_survive_cache_hits_and_a_fresh_tokenizer(tmp_path, local_model):
    path, tokenizer = local_model
    train_file, val_file = tmp_path / "train.jsonl", tmp_path / "validation.jsonl"
    rows = [{"text": "good film", "label": 1}, {"text": "bad film", "label": 0}]
    write_rows(train_file, rows)
    write_rows(val_file, rows)
    config = TrainingConfig(
        model_name_or_path=str(path),
        train_file=str(train_file),
        validation_file=str(val_file),
        task="custom",
        max_length=16,
    )
    first = prepare_data(config, tokenizer)
    fresh_tokenizer = BertTokenizerFast.from_pretrained(path)
    cached = prepare_data(config, fresh_tokenizer)
    assert first.metadata == cached.metadata
    changed = prepare_data(replace(config, max_length=12), fresh_tokenizer)
    assert first.metadata["tokenized_fingerprints"] != changed.metadata["tokenized_fingerprints"]


def test_results_during_training_leave_unknown_metrics_empty_and_log_untouched(tmp_path):
    run = tmp_path / "outputs" / "bert-sst2"
    run.mkdir(parents=True)
    config = TrainingConfig(epochs=1, batch_size=2, gradient_accumulation_steps=2)
    (run / "config.json").write_text(json.dumps(config.to_dict()))
    (run / "data.json").write_text(json.dumps({"train_rows": 9}))
    log = run / "metrics.jsonl"
    content = json.dumps({"event": "train", "step": 1, "loss": 0.75}) + '\n{"event":'
    log.write_text(content)
    target = tmp_path / "results.csv"
    export_results(str(run.parent), str(target))
    with target.open(encoding="utf-8-sig", newline="") as handle:
        (row,) = csv.DictReader(handle)
    assert row["status"] == "unfinished"
    assert row["step"] == "1" and row["total_steps"] == "3"
    assert row["train_loss"] == "0.75"
    assert row["accuracy"] == row["validation_loss"] == ""
    assert log.read_text() == content


def test_results_preserve_final_and_best_metrics_as_separate_values(tmp_path):
    run = tmp_path / "outputs" / "bert-sst2"
    run.mkdir(parents=True)
    config = TrainingConfig(max_updates=2)
    (run / "config.json").write_text(json.dumps(config.to_dict()))
    records = [
        {"event": "train", "step": 2, "loss": 0.4},
        {
            "event": "validation",
            "step": 2,
            "metrics": {"validation": {"loss": 0.3, "accuracy": 0.9}},
        },
    ]
    (run / "metrics.jsonl").write_text("\n".join(json.dumps(row) for row in records) + "\n")
    (run / "summary.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "global_step": 2,
                "best_step": 1,
                "best_metric": 0.95,
            }
        )
    )
    (run / "best_metrics.json").write_text(
        json.dumps(
            {
                "step": 1,
                "primary_split": "validation",
                "selection_metric": "accuracy",
                "metrics": {"validation": {"accuracy": 0.95}},
            }
        )
    )
    target = tmp_path / "results.csv"
    export_results(str(run.parent), str(target))
    with target.open(encoding="utf-8-sig", newline="") as handle:
        (row,) = csv.DictReader(handle)
    assert row["status"] == "completed"
    assert row["accuracy"] == "0.9" and row["validation_step"] == "2"
    assert row["best_metric"] == "0.95" and row["best_step"] == "1"
    assert export_results(str(tmp_path / "missing"), str(tmp_path / "empty.csv"))["runs"] == 0
