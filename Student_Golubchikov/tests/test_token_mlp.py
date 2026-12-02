"""Offline tests: no model/data downloads or GPU required."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from freelb.algorithm import FreeLB
from freelb.config import FreeLBConfig, TrainingConfig
from freelb.token_mlp import TokenMLP, learned_ascent_step
from freelb.training import FreeLBTrainer, seed_everything


torch.set_num_threads(1)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(20, 6)
        self.proj = nn.Linear(6, 9)
        self.dropout = nn.Dropout(0.15)
        self.head = nn.Linear(9, 2)
        self.config = SimpleNamespace(model_type='bert', _attn_implementation='eager')

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, labels=None):
        x = self.emb(input_ids) if inputs_embeds is None else inputs_embeds
        x = self.dropout(torch.tanh(self.proj(x)))
        x = (x * attention_mask.unsqueeze(-1)).sum(1) / attention_mask.sum(1, keepdim=True)
        logits = self.head(x)
        return SimpleNamespace(loss=nn.functional.cross_entropy(logits, labels), logits=logits)

    def save_pretrained(self, directory):
        torch.save(self.state_dict(), directory / 'toy.pt')


def batch():
    return {'input_ids': torch.tensor([[1, 2, 3, 0], [4, 5, 6, 7]]),
            'attention_mask': torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]]),
            'labels': torch.tensor([0, 1])}


def test_initial_controller_matches_baseline_and_learns():
    seed_everything(5)
    model = ToyModel().train()
    other = deepcopy(model)
    controller = TokenMLP()
    cfg = FreeLBConfig(token_mlp=True)
    seed_everything(18)
    baseline = FreeLB().backward(model, batch())
    seed_everything(18)
    learned = FreeLB(cfg, controller).backward(other, batch())
    assert learned.step_losses == pytest.approx(baseline.step_losses, abs=1e-7)
    for a, b in zip(model.parameters(), other.parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-7, rtol=1e-5)
    assert sum(p.grad.abs().sum().item() for p in controller.parameters()) > 1e-8
    before = deepcopy(controller.state_dict())
    torch.optim.Adam(controller.parameters(), lr=1e-3).step()
    assert any(not torch.equal(p, before[k]) for k, p in controller.state_dict().items())


@pytest.mark.parametrize('shape', [(2, 4, 6), (2, 3, 4, 6)])
def test_projection_padding_and_zero_gradient(shape):
    torch.manual_seed(7)
    cfg = FreeLBConfig(token_mlp=True, max_norm=0.1)
    controller = TokenMLP()
    delta = torch.randn(shape)
    mask = torch.ones((*shape[:-1], 1))
    mask[..., -1, :] = 0
    for gradient in (torch.randn(shape), torch.zeros(shape)):
        result = learned_ascent_step(delta, gradient, mask, cfg, controller, 0)
        assert torch.isfinite(result).all()
        assert result.reshape(shape[0], -1).norm(dim=1).max() <= 0.100001
        assert torch.count_nonzero(result * (1 - mask)) == 0
        result.sum().backward()
        assert all(torch.isfinite(p.grad).all() for p in controller.parameters())
        controller.zero_grad()


def test_vjp_matches_explicit_next_loss_and_ascent_sign():
    torch.manual_seed(22)
    cfg = FreeLBConfig(token_mlp=True, max_norm=None, step_size=0.3)
    controller = TokenMLP()
    other = deepcopy(controller)
    delta, gradient, target = (torch.randn(2, 4, 6) for _ in range(3))
    mask = torch.ones(2, 4, 1)
    candidate = learned_ascent_step(delta, gradient, mask, cfg, controller, 0)
    leaf = candidate.detach().requires_grad_()
    # Use the same loss scaling as FreeLB.backward with K=3.
    (torch.sin(leaf * target).sum() / 3).backward()
    candidate.backward(-leaf.grad * 3 / 2)
    explicit = learned_ascent_step(delta, gradient, mask, cfg, other, 0)
    (-torch.sin(explicit * target).sum() / 2).backward()
    for a, b in zip(controller.parameters(), other.parameters()):
        torch.testing.assert_close(a.grad, b.grad)
    before = torch.sin(candidate.detach() * target).sum()
    torch.optim.SGD(controller.parameters(), lr=0.1).step()
    after = torch.sin(learned_ascent_step(delta, gradient, mask, cfg, controller, 0) * target).sum()
    assert after > before


def test_gradient_accumulation_weights_controller_and_bert():
    torch.manual_seed(9)
    model, controller = ToyModel(), TokenMLP()
    cfg = FreeLBConfig(token_mlp=True)
    reference, reference_controller = deepcopy(model), deepcopy(controller)
    torch.manual_seed(90)
    FreeLB(cfg, controller).backward(model, batch(), loss_weight=0.25)
    torch.manual_seed(90)
    FreeLB(cfg, reference_controller).backward(reference, batch())
    for a, b in zip(list(model.parameters()) + list(controller.parameters()),
                    list(reference.parameters()) + list(reference_controller.parameters())):
        torch.testing.assert_close(a.grad, b.grad * 0.25, atol=1e-7, rtol=1e-4)


def test_resume_preserves_mlp_optimizer_rng_and_model(tmp_path):
    seed_everything(42)
    initial = ToyModel()
    cfg = TrainingConfig(output_dir=str(tmp_path / 'full'), device='cpu',
                         batch_size=2, gradient_accumulation_steps=2, epochs=3,
                         max_updates=4, eval_every_updates=2, save_every_updates=1,
                         freelb=FreeLBConfig(token_mlp=True))
    b = batch()
    data = [{k: v[i] for k, v in b.items()} for i in range(2)] * 4
    seed_everything(60)
    full = FreeLBTrainer(deepcopy(initial), cfg)
    full.fit(data, {'validation': data})
    cfg2 = replace(cfg, output_dir=str(tmp_path / 'split'))
    seed_everything(60)
    split = FreeLBTrainer(deepcopy(initial), cfg2)
    split.fit(data, {'validation': data}, stop_after_updates=1)
    resumed = FreeLBTrainer(deepcopy(initial), cfg2)
    resumed.fit(data, {'validation': data}, resume_from=tmp_path / 'split/last.pt')
    for expected, actual in ((full.model, resumed.model), (full.controller, resumed.controller)):
        for a, b in zip(expected.parameters(), actual.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert full.best_metric == resumed.best_metric
    state = torch.load(tmp_path / 'split/last.pt', weights_only=False)
    assert state['token_mlp_optimizer']['state']
    assert (tmp_path / 'split/model/token_mlp.pt').exists()
    # A deliberate stop flushed even a short (<100 records) log.
    assert (tmp_path / 'split/metrics.jsonl').read_text().count('"event": "train"') == 4


def test_old_baseline_checkpoint_compatibility(tmp_path):
    cfg = TrainingConfig(output_dir=str(tmp_path), device='cpu', max_updates=2,
                         batch_size=2, gradient_accumulation_steps=1)
    b = batch()
    data = [{k: v[i] for k, v in b.items()} for i in range(2)]
    trainer = FreeLBTrainer(ToyModel(), cfg)
    trainer.fit(data, {'validation': data}, stop_after_updates=1)
    state = torch.load(tmp_path / 'last.pt', weights_only=False)
    for k in ('token_mlp', 'mlp_hidden_size', 'mlp_learning_rate', 'mlp_max_grad_norm'):
        state['config']['freelb'].pop(k)
    state.pop('token_mlp')
    state.pop('token_mlp_optimizer')
    torch.save(state, tmp_path / 'last.pt')
    result = FreeLBTrainer(ToyModel(), cfg).fit(
        data, {'validation': data}, resume_from=tmp_path / 'last.pt')
    assert result['status'] == 'completed'


def test_invalid_configs():
    with pytest.raises(ValueError):
        FreeLBConfig(token_mlp=True, token_power=0.5)
    with pytest.raises(ValueError):
        FreeLBConfig(token_mlp=True, num_forwards=1)
    with pytest.raises(ValueError):
        FreeLB(FreeLBConfig(token_mlp=True))


def test_tiny_bert_training_and_export(tmp_path):
    from transformers import BertConfig, BertForSequenceClassification

    seed_everything(42)
    bert_config = BertConfig(vocab_size=20, hidden_size=12, num_hidden_layers=1,
                             num_attention_heads=3, intermediate_size=24,
                             max_position_embeddings=16)
    bert_config._attn_implementation = 'eager'
    model = BertForSequenceClassification(bert_config)
    cfg = TrainingConfig(output_dir=str(tmp_path), device='cpu', max_updates=2,
                         batch_size=2, gradient_accumulation_steps=1,
                         freelb=FreeLBConfig(token_mlp=True))
    trainer = FreeLBTrainer(model, cfg)
    before = deepcopy(trainer.controller.state_dict())
    b = batch()
    data = [{k: v[i] for k, v in b.items()} for i in range(2)]
    result = trainer.fit(data, {'validation': data})
    assert result['status'] == 'completed'
    assert any(not torch.equal(p, before[k]) for k, p in trainer.controller.state_dict().items())
    reloaded = BertForSequenceClassification.from_pretrained(tmp_path / 'model')
    for a, b in zip(model.parameters(), reloaded.parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
