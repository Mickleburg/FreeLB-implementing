"""FreeLB: embedding perturbations, shared dropout and averaged gradients."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TypeVar

import torch
from torch import Tensor, nn

from .config import FreeLBConfig
from .token_mlp import TokenMLP, learned_ascent_step


def example_norm(tensor: Tensor) -> Tensor:
    """One FP32 norm per batch item, including all tokens (and choices, if present)."""
    return torch.linalg.vector_norm(tensor.float().reshape(tensor.shape[0], -1), dim=1)


def _broadcast(vector: Tensor, target: Tensor) -> Tensor:
    return vector.reshape(-1, *([1] * (target.ndim - 1)))


def project(delta: Tensor, mask: Tensor, max_norm: float | None) -> Tensor:
    delta = delta.float() * mask
    if max_norm is not None:
        scale = (max_norm / example_norm(delta).clamp_min(1e-12)).clamp(max=1)
        delta = delta * _broadcast(scale, delta)
    return delta.detach()


def initialize_delta(
    embeddings: Tensor,
    attention_mask: Tensor,
    config: FreeLBConfig,
    generator: torch.Generator | None = None,
) -> Tensor:
    mask = attention_mask.unsqueeze(-1).to(dtype=torch.float32)
    dims = attention_mask.reshape(embeddings.shape[0], -1).sum(1).float() * embeddings.shape[-1]
    if torch.any(dims <= 0):
        raise ValueError("Every example must contain at least one non-padding token")
    delta = torch.zeros_like(embeddings, dtype=torch.float32)
    if config.init_magnitude:
        delta.uniform_(-1, 1, generator=generator)
        delta *= mask * _broadcast(config.init_magnitude / dims.sqrt(), delta)
    if config.project_initial:
        delta = project(delta, mask, config.max_norm)
    return delta.detach()


def ascent_step(delta: Tensor, gradient: Tensor, mask: Tensor, config: FreeLBConfig) -> Tensor:
    gradient = gradient.detach().float() * mask
    if not torch.isfinite(gradient).all():
        raise FloatingPointError("Non-finite perturbation gradient")
    if config.token_power != 0:
        # Relative scaling avoids overflow/underflow; the common per-example
        # factor cancels in the subsequent global L2 normalization.
        scale = gradient.abs().reshape(gradient.shape[0], -1).amax(dim=1)
        gradient = gradient / _broadcast(scale.clamp_min(torch.finfo(torch.float32).tiny), gradient)
        token_norm = torch.linalg.vector_norm(gradient, dim=-1, keepdim=True)
        largest = token_norm.reshape(gradient.shape[0], -1).amax(dim=1)
        coefficient = token_norm / _broadcast(largest.clamp_min(1e-12), token_norm)
        coefficient = coefficient.pow(config.token_power)
        gradient = gradient * coefficient
    direction = gradient / _broadcast(example_norm(gradient).clamp_min(1e-12), gradient)
    with torch.no_grad():
        return project(delta + config.step_size * direction, mask, config.max_norm)


T = TypeVar("T")


class DropoutReplay:
    """Replay CPU/CUDA randomness; advance the external stream by one forward.

    Each call to a shared ALBERT layer keeps its own position in the RNG stream.
    Different layers/calls therefore retain different masks, which repeat over K.
    Use with eager attention and without checkpointing or stochastic backward.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        if device.type not in {"cpu", "cuda"}:
            raise ValueError("Dropout replay currently supports CPU and CUDA")

    def _capture(self) -> tuple:
        cuda = torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None
        return torch.get_rng_state(), cuda

    def _restore(self, state: tuple) -> None:
        torch.set_rng_state(state[0])
        if state[1] is not None:
            torch.cuda.set_rng_state(state[1], self.device)

    def __enter__(self) -> DropoutReplay:
        self.initial = self._capture()
        self.after_first = None
        return self

    def __call__(self, forward: Callable[[], T]) -> T:
        self._restore(self.initial)
        result = forward()
        if self.after_first is None:
            self.after_first = self._capture()
        return result

    def __exit__(self, *exc: object) -> None:
        self._restore(self.after_first if self.after_first is not None else self.initial)


@dataclass(frozen=True)
class FreeLBResult:
    loss: float
    step_losses: tuple[float, ...]
    delta_norms: tuple[float, ...]  # max per-example norm at each evaluated point
    delta_to_embedding_ratio: float


def embedding_inputs(model: nn.Module, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Preserve RoBERTa padding-aware positions when supplying inputs_embeds."""
    inputs = {key: value for key, value in batch.items() if key != "input_ids"}
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    if model_type in {"roberta", "xlm-roberta"} and "position_ids" not in inputs:
        padding_idx = model.get_input_embeddings().padding_idx
        mask = batch["input_ids"].ne(padding_idx).long()
        inputs["position_ids"] = mask.cumsum(dim=-1) * mask + padding_idx
    return inputs


class FreeLB:
    """Accumulate the mean of K parameter gradients without updating model weights.

    Caller owns zero_grad(), clipping, optimizer.step() and scheduler.step().
    `loss_weight` is the minibatch's weight in a gradient accumulation window.
    Scalar model loss must already be a mean over examples. Only FP32 training
    on one device is supported. `on_step` is a synchronous diagnostics hook and
    must not mutate tensors/model/RNG. It receives (index, detached delta, raw loss).
    """

    def __init__(self, config: FreeLBConfig | None = None, controller: TokenMLP | None = None) -> None:
        self.config = config or FreeLBConfig()
        self.controller = controller
        if self.config.token_mlp != (controller is not None):
            raise ValueError("Provide a controller exactly when token_mlp=True")

    def backward(
        self,
        model: nn.Module,
        batch: Mapping[str, Tensor],
        *,
        loss_weight: float = 1.0,
        generator: torch.Generator | None = None,
        on_step: Callable[[int, Tensor, float], None] | None = None,
    ) -> FreeLBResult:
        if not model.training:
            raise ValueError("FreeLB.backward requires model.train(); dropout stays enabled")
        if not math.isfinite(loss_weight) or loss_weight <= 0:
            raise ValueError("loss_weight must be finite and positive")
        if "inputs_embeds" in batch or "input_ids" not in batch or "labels" not in batch:
            raise ValueError("Batch must have input_ids and labels, and no inputs_embeds")
        if getattr(model, "is_gradient_checkpointing", False):
            raise ValueError("Disable gradient checkpointing for dropout replay")
        config = getattr(model, "config", None)
        implementation = getattr(config, "_attn_implementation", "eager")
        if implementation not in {None, "eager"}:
            raise ValueError("Load the model with attn_implementation='eager' for dropout replay")
        ids = batch["input_ids"]
        if torch.is_autocast_enabled(ids.device.type):
            raise ValueError("FreeLB.backward currently requires FP32 without autocast")
        if ids.ndim not in (2, 3) or ids.shape[0] == 0:
            raise ValueError("input_ids must have shape [B,L] or [B,C,L] with a nonempty batch")
        attention_mask = batch.get("attention_mask")
        if attention_mask is None or attention_mask.shape != ids.shape:
            raise ValueError("attention_mask must have the same shape as input_ids")
        if not torch.all((attention_mask == 0) | (attention_mask == 1)):
            raise ValueError("attention_mask must be binary")
        embedding_layer = model.get_input_embeddings()
        if embedding_layer.weight.dtype != torch.float32:
            raise ValueError("This implementation trains in FP32; load float32 model weights")
        if not embedding_layer.weight.requires_grad:
            raise ValueError("FreeLB fine-tunes the embedding table; it must require gradients")
        if any(p.device != ids.device for p in model.parameters()):
            raise ValueError("The model and input tensors must be on a single device")
        with torch.no_grad():
            clean = embedding_layer(ids)
            clean_norm = example_norm(clean * attention_mask.unsqueeze(-1))
            delta = initialize_delta(clean, attention_mask, self.config, generator)
            del clean
        inputs = embedding_inputs(model, batch)
        mask = attention_mask.unsqueeze(-1).float()
        losses: list[float] = []
        norms: list[float] = []
        ratio = 0.0
        candidate = None
        with DropoutReplay(ids.device) as forward:
            for step in range(self.config.num_forwards):
                delta.requires_grad_()

                def run_forward(delta_for_step: Tensor = delta) -> Tensor:
                    # A fresh graph on every iteration also trains the embedding table.
                    return model(inputs_embeds=embedding_layer(ids) + delta_for_step, **inputs).loss

                loss = forward(run_forward)
                if loss is None or loss.ndim != 0 or not torch.isfinite(loss):
                    raise FloatingPointError("Model must return a finite scalar mean loss")
                raw_loss = float(loss.detach())
                losses.append(raw_loss)
                norm = example_norm(delta.detach())
                norms.append(float(norm.max()))
                ratio = float((norm / clean_norm.clamp_min(1e-12)).mean())
                if on_step is not None:
                    on_step(step, delta.detach(), raw_loss)
                (loss * (loss_weight / self.config.num_forwards)).backward()
                if candidate is not None:
                    if delta.grad is None:
                        raise RuntimeError("Model loss is disconnected from input embeddings")
                    # delta is a leaf detached from candidate. Reuse its loss gradient
                    # as a VJP through the previous MLP ascent step only. Negative sign
                    # makes the controller maximize the next loss. No Hessians or BERT
                    # parameter gradients are created by this separate graph.
                    candidate.backward(
                        -delta.grad.detach() * self.config.num_forwards
                        / (self.config.num_forwards - 1)
                    )
                    candidate = None
                if step + 1 < self.config.num_forwards:
                    if delta.grad is None:
                        raise RuntimeError("Model loss is disconnected from input embeddings")
                    if self.controller is None:
                        delta = ascent_step(delta, delta.grad, mask, self.config)
                    else:
                        candidate = learned_ascent_step(
                            delta, delta.grad, mask, self.config, self.controller, step
                        )
                        delta = candidate.detach()
        return FreeLBResult(
            loss=sum(losses) / len(losses),
            step_losses=tuple(losses),
            delta_norms=tuple(norms),
            delta_to_embedding_ratio=ratio,
        )
