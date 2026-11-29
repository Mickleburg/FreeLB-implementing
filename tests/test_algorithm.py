from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from freelb import FreeLB, FreeLBConfig
from freelb.algorithm import (
    DropoutReplay,
    ascent_step,
    embedding_inputs,
    example_norm,
    initialize_delta,
)

from .helpers import SyntheticDataset, tiny_model


def batch_for(model, problem_type="classification"):
    data = SyntheticDataset(2, pad_token_id=model.config.pad_token_id, problem_type=problem_type)
    return {key: torch.stack([data[0][key], data[1][key]]) for key in data[0]}


@pytest.mark.parametrize("model_type", ["bert", "roberta", "albert"])
@pytest.mark.parametrize("problem_type", ["classification", "regression", "multiple_choice"])
def test_all_paper_architectures_and_losses(model_type, problem_type):
    model = tiny_model(model_type, problem_type).train()
    batch = batch_for(model, problem_type)
    initial = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    seen = []

    def inspect(step, delta, loss):
        assert torch.isfinite(delta).all()
        assert torch.all(delta[batch["attention_mask"] == 0] == 0)
        assert example_norm(delta).max() <= 0.050001
        seen.append(delta.clone())
        for name, parameter in model.named_parameters():
            assert torch.equal(parameter, initial[name])  # No inner optimizer steps.

    result = FreeLB(FreeLBConfig(3, 0.02, 0.01, 0.05)).backward(model, batch, on_step=inspect)
    assert len(seen) == 3
    assert len(result.step_losses) == 3
    assert result.loss == pytest.approx(sum(result.step_losses) / 3)
    assert not torch.equal(seen[0], seen[1])
    gradient = model.get_input_embeddings().weight.grad
    assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    before = model.get_input_embeddings().weight.detach().clone()
    torch.optim.SGD(model.parameters(), lr=0.1).step()
    assert not torch.equal(before, model.get_input_embeddings().weight)


@pytest.mark.parametrize("model_type", ["bert", "roberta", "albert"])
def test_zero_perturbation_reduces_to_clean_training(model_type):
    model = tiny_model(model_type).train()
    clean_model = deepcopy(model)
    batch = batch_for(model)
    state = torch.get_rng_state()
    result = FreeLB(FreeLBConfig(1, 0, 0, 0)).backward(model, batch)
    torch.set_rng_state(state)
    expected = clean_model(**batch).loss
    expected.backward()
    assert result.loss == pytest.approx(float(expected.detach()), abs=1e-7)
    for actual, reference in zip(model.parameters(), clean_model.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, reference.grad, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("model_type", ["bert", "roberta", "albert"])
def test_accumulated_gradient_equals_mean_loss_gradient(model_type):
    model = tiny_model(model_type).train()
    reference = deepcopy(model)
    batch = batch_for(model)
    deltas = []

    def inspect(step, delta, loss):
        deltas.append(delta.clone())

    # Initialization uses a separate RNG, so the reference forward state is known.
    initial_state = torch.get_rng_state()
    result = FreeLB(FreeLBConfig(3, 0.01, 0.01, 0.05)).backward(
        model, batch, on_step=inspect, generator=torch.Generator().manual_seed(71), loss_weight=0.4
    )
    losses = []
    for delta in deltas:
        torch.set_rng_state(initial_state)
        output = reference(
            inputs_embeds=reference.get_input_embeddings()(batch["input_ids"]) + delta,
            **embedding_inputs(reference, batch),
        )
        losses.append(output.loss)
    (torch.stack(losses).mean() * 0.4).backward()
    assert result.step_losses == pytest.approx([float(loss.detach()) for loss in losses])
    for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, expected.grad, atol=1e-6, rtol=2e-5)


def test_roberta_embedding_path_preserves_left_and_right_padding_positions():
    model = tiny_model("roberta").eval()
    ids = torch.tensor([[0, 6, 2, 1, 1], [1, 1, 0, 6, 2]])
    batch = {"input_ids": ids, "attention_mask": ids.ne(1).long()}
    with torch.no_grad():
        actual = model(
            inputs_embeds=model.get_input_embeddings()(ids), **embedding_inputs(model, batch)
        ).logits
        expected = model(**batch).logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_analytic_gradient_ascent_direction_and_projection_are_per_example():
    delta = torch.zeros(2, 3, 2)
    gradient = torch.tensor(
        [[[3.0, 4.0], [0.0, 0.0], [100.0, 100.0]], [[0.0, 2.0], [0.0, 0.0], [100.0, 100.0]]]
    )
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]]).unsqueeze(-1)
    config = FreeLBConfig(3, 0.5, 0, 0.2)
    result = ascent_step(delta, gradient, mask, config)
    expected = torch.tensor(
        [[[0.12, 0.16], [0.0, 0.0], [0.0, 0.0]], [[0.0, 0.2], [0.0, 0.0], [0.0, 0.0]]]
    )
    torch.testing.assert_close(result, expected)
    assert result.is_leaf and not result.requires_grad


def test_zero_and_small_gradients_do_not_produce_nan():
    config = FreeLBConfig(3, 0.1, 0, 0.1)
    delta = torch.zeros(2, 3, 4)
    mask = torch.ones(2, 3, 1)
    for value in [0.0, 1e-30]:
        result = ascent_step(delta, torch.full_like(delta, value), mask, config)
        assert torch.isfinite(result).all()
        assert example_norm(result).max() <= 0.100001


def test_initialization_scales_by_actual_nonpadding_dimensions():
    config = FreeLBConfig(init_magnitude=0.1, max_norm=None)
    embeddings = torch.zeros(2, 4, 3)
    mask = torch.tensor([[1, 1, 1, 1], [1, 0, 0, 0]])
    result = initialize_delta(embeddings, mask, config, torch.Generator().manual_seed(5))
    expected = torch.empty_like(embeddings).uniform_(
        -1, 1, generator=torch.Generator().manual_seed(5)
    )
    expected *= mask.unsqueeze(-1) * (0.1 / torch.sqrt(mask.sum(-1) * 3)).reshape(-1, 1, 1)
    torch.testing.assert_close(result, expected)
    assert torch.all(example_norm(result) <= 0.1)


def test_initial_projection_can_explicitly_reproduce_legacy_behavior():
    embeddings = torch.zeros(2, 3, 4)
    mask = torch.ones(2, 3)
    strict = initialize_delta(embeddings, mask, FreeLBConfig(init_magnitude=1, max_norm=0.001))
    legacy = initialize_delta(
        embeddings, mask, FreeLBConfig(init_magnitude=1, max_norm=0.001, project_initial=False)
    )
    assert example_norm(strict).max() <= 0.001001
    assert example_norm(legacy).min() > 0.001


def test_rng_replay_matches_masks_per_call_and_advances_once():
    layer = nn.Dropout(0.5).train()
    x = torch.ones(512)
    state = torch.get_rng_state()
    with DropoutReplay(torch.device("cpu")) as forward:
        first = forward(lambda: (layer(x), layer(x)))
        second = forward(lambda: (layer(x), layer(x)))
    next_random = torch.rand(10)
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])
    assert not torch.equal(first[0], first[1])
    torch.set_rng_state(state)
    layer(x)
    layer(x)
    assert torch.equal(next_random, torch.rand(10))


def test_rng_restored_if_forward_raises():
    state = torch.get_rng_state()

    def broken():
        torch.rand(100)
        raise RuntimeError("forward failed")

    with pytest.raises(RuntimeError, match="forward failed"):
        with DropoutReplay(torch.device("cpu")) as forward:
            forward(broken)
    assert torch.equal(state, torch.get_rng_state())


@pytest.mark.parametrize(
    "change,match",
    [
        ("eval", "model.train"),
        ("allpad", "non-padding"),
        ("mask", "binary"),
        ("checkpointing", "checkpointing"),
        ("fp16", "FP32"),
    ],
)
def test_invalid_training_inputs_fail_early(change, match):
    model = tiny_model().train()
    batch = batch_for(model)
    if change == "eval":
        model.eval()
    elif change == "allpad":
        batch["attention_mask"].zero_()
    elif change == "mask":
        batch["attention_mask"][0, 0] = 2
    elif change == "checkpointing":
        model.gradient_checkpointing_enable()
    elif change == "fp16":
        model.half()
    with pytest.raises(ValueError, match=match):
        FreeLB().backward(model, batch)


def test_existing_parameter_gradients_are_accumulated_not_erased():
    model = tiny_model().train()
    batch = batch_for(model)
    reference = deepcopy(model)
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    state = torch.get_rng_state()
    FreeLB(FreeLBConfig(1, 0, 0, 0)).backward(model, batch)
    torch.set_rng_state(state)
    reference(**batch).loss.backward()
    for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, expected.grad + 1)


def test_nonfinite_loss_rejected_before_backward():
    class BadModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = nn.Embedding(10, 4)

        def get_input_embeddings(self):
            return self.embeddings

        def forward(self, inputs_embeds, **kwargs):
            return SimpleNamespace(loss=inputs_embeds.sum() * float("nan"))

    model = BadModel().train()
    with pytest.raises(FloatingPointError):
        FreeLB().backward(
            model,
            {
                "input_ids": torch.ones(2, 3, dtype=torch.long),
                "attention_mask": torch.ones(2, 3),
                "labels": torch.zeros(2),
            },
        )
    assert model.embeddings.weight.grad is None


def test_autocast_fails_explicitly_instead_of_silently_mixing_precision():
    model = tiny_model().train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(ValueError, match="without autocast"):
            FreeLB().backward(model, batch_for(model))
