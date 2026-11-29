import json
from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from transformers import AutoModelForSequenceClassification

from freelb.config import FreeLBConfig, TrainingConfig
from freelb.training import FreeLBTrainer, seed_everything

from .helpers import SyntheticDataset, tiny_model


def training_config(path, **kwargs):
    return TrainingConfig(
        output_dir=str(path),
        task="synthetic",
        batch_size=2,
        gradient_accumulation_steps=2,
        epochs=2,
        learning_rate=1e-3,
        device="cpu",
        **kwargs,
    )


def test_resume_matches_uninterrupted_training_with_dropout_and_partial_window(tmp_path):
    initial = tiny_model()
    data = SyntheticDataset(5)
    config = training_config(tmp_path / "full")
    seed_everything(81)
    full = FreeLBTrainer(deepcopy(initial), config)
    full_summary = full.fit(data, {"validation": data})

    config = replace(config, output_dir=str(tmp_path / "resumed"))
    seed_everything(81)
    partial = FreeLBTrainer(deepcopy(initial), config)
    partial_summary = partial.fit(data, {"validation": data}, stop_after_updates=1)
    assert partial_summary["status"] == "stopped"
    seed_everything(9999)  # Resume must restore, rather than use, the current RNG.
    resumed = FreeLBTrainer(deepcopy(initial), config)
    resumed_summary = resumed.fit(
        data, {"validation": data}, resume_from=tmp_path / "resumed" / "last.pt"
    )
    assert full_summary["global_step"] == resumed_summary["global_step"] == 4
    assert full_summary["best_metric"] == resumed_summary["best_metric"]
    for expected, actual in zip(full.model.parameters(), resumed.model.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert full.scheduler.state_dict() == resumed.scheduler.state_dict()
    assert full.optimizer.param_groups[0]["lr"] == resumed.optimizer.param_groups[0]["lr"]
    records = [
        json.loads(line)
        for line in (tmp_path / "resumed" / "metrics.jsonl").read_text().splitlines()
    ]
    assert [item["step"] for item in records if item["event"] == "train"] == [1, 2, 3, 4]


def test_accumulation_weights_examples_including_last_short_batch(tmp_path):
    model = tiny_model()
    for layer in model.modules():
        if isinstance(layer, torch.nn.Dropout):
            layer.p = 0
    reference = deepcopy(model)
    data = SyntheticDataset(5)
    config = TrainingConfig(
        output_dir=str(tmp_path / "accumulation"),
        epochs=1,
        task="synthetic",
        batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-3,
        warmup_ratio=0,
        weight_decay=0,
        max_grad_norm=0,
        device="cpu",
        freelb=FreeLBConfig(1, 0, 0, 0),
    )
    trainer = FreeLBTrainer(model, config)
    trainer.fit(data, {"validation": data})
    inputs = {key: torch.stack([data[i][key] for i in range(len(data))]) for key in data[0]}
    optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3, weight_decay=0)
    reference(**inputs).loss.backward()
    optimizer.step()
    for expected, actual in zip(reference.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    assert trainer.global_step == 1


def test_export_roundtrip_and_nonempty_output_protection(tmp_path):
    data = SyntheticDataset(3)
    config = training_config(tmp_path / "run", max_updates=1)
    trainer = FreeLBTrainer(tiny_model(), config)
    trainer.fit(data, {"validation": data})
    reloaded = AutoModelForSequenceClassification.from_pretrained(tmp_path / "run" / "model")
    trainer.model.eval()
    reloaded.eval()
    inputs = {key: value.unsqueeze(0) for key, value in data[0].items()}
    with torch.no_grad():
        torch.testing.assert_close(trainer.model(**inputs).logits, reloaded(**inputs).logits)
    with pytest.raises(FileExistsError):
        FreeLBTrainer(tiny_model(), config).fit(data, {"validation": data})


def test_resume_rejects_changed_schedule_or_dataset(tmp_path):
    data = SyntheticDataset(3)
    config = training_config(tmp_path / "run")
    FreeLBTrainer(tiny_model(), config).fit(data, {"validation": data}, stop_after_updates=1)
    checkpoint = tmp_path / "run" / "last.pt"
    with pytest.raises(ValueError, match="same configuration"):
        FreeLBTrainer(tiny_model(), replace(config, learning_rate=0.1)).fit(
            data, {"validation": data}, resume_from=checkpoint
        )
    with pytest.raises(ValueError, match="data differs"):
        FreeLBTrainer(tiny_model(), config).fit(
            SyntheticDataset(4), {"validation": data}, resume_from=checkpoint
        )


def test_periodic_checkpoint_exists_before_an_epoch_finishes(tmp_path, monkeypatch):
    data = SyntheticDataset(9)
    config = training_config(tmp_path / "run", save_every_updates=1)
    trainer = FreeLBTrainer(tiny_model(), config)
    original = trainer.algorithm.backward
    calls = 0

    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            checkpoint = tmp_path / "run" / "last.pt"
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            assert state["global_step"] == 1
            assert state["epoch"] == 0
            assert state["next_batch"] == 2
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    monkeypatch.setattr(trainer.algorithm, "backward", interrupted)
    with pytest.raises(KeyboardInterrupt):
        trainer.fit(data, {"validation": data})
    recovered = FreeLBTrainer(tiny_model(), config)
    summary = recovered.fit(data, {"validation": data}, resume_from=tmp_path / "run" / "last.pt")
    assert summary["status"] == "completed"
