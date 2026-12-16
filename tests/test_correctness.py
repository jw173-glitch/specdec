"""Correctness tests that run on CPU with tiny randomly-initialized Qwen3 models.

No downloads needed, so these run locally and in CI in a few seconds.
"""
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from specdec import autoregressive_generate, speculative_generate
from specdec.sampling import verify_greedy, verify_stochastic

VOCAB = 64


def tiny_qwen3(seed: int, layers: int) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
    )
    return Qwen3ForCausalLM(cfg).eval()


@pytest.fixture(scope="module")
def models():
    return tiny_qwen3(seed=0, layers=4), tiny_qwen3(seed=1, layers=1)


@pytest.fixture(scope="module")
def prompt():
    g = torch.Generator().manual_seed(123)
    return torch.randint(0, VOCAB, (1, 12), generator=g)


def test_autoregressive_matches_hf_generate(models, prompt):
    target, _ = models
    ours = autoregressive_generate(target, prompt, max_new_tokens=30).tokens
    target.generation_config.eos_token_id = None  # random model: never stop early
    ref = target.generate(prompt, max_new_tokens=30, do_sample=False, pad_token_id=0)
    assert torch.equal(ours, ref)


@pytest.mark.parametrize("gamma", [1, 2, 4, 7])
def test_greedy_speculative_is_lossless(models, prompt, gamma):
    """With greedy decoding, speculative output must equal the target's own output token-for-token."""
    target, draft = models
    ref = autoregressive_generate(target, prompt, max_new_tokens=40).tokens
    out = speculative_generate(target, draft, prompt, max_new_tokens=40, gamma=gamma)
    assert torch.equal(out.tokens, ref)
    assert out.rounds == len(out.accepted_per_round)


def test_self_draft_accepts_everything(models, prompt):
    """If draft == target, every greedy draft token must be accepted."""
    target, _ = models
    out = speculative_generate(target, target, prompt, max_new_tokens=40, gamma=4)
    assert all(a == 4 for a in out.accepted_per_round[:-1])


def test_verify_greedy():
    logits = torch.full((4, 8), -1.0)
    for pos, tok in enumerate([3, 5, 1, 2]):
        logits[pos, tok] = 1.0
    assert verify_greedy(torch.tensor([3, 5, 1]), logits) == (3, 2)
    assert verify_greedy(torch.tensor([3, 6, 1]), logits) == (1, 5)
    assert verify_greedy(torch.tensor([0, 5, 1]), logits) == (0, 3)


def test_rejection_sampling_preserves_target_distribution():
    """The first emitted token must be distributed exactly as the target's q, whatever the draft p is."""
    g = torch.Generator().manual_seed(0)
    V, N = 6, 60_000
    p = torch.tensor([0.5, 0.2, 0.1, 0.1, 0.05, 0.05])
    q = torch.tensor([0.1, 0.1, 0.4, 0.2, 0.15, 0.05])
    counts = torch.zeros(V)
    for _ in range(N):
        x = torch.multinomial(p, 1, generator=g)
        n_acc, nxt = verify_stochastic(x, p.unsqueeze(0), torch.stack([q, q]), g)
        counts[int(x) if n_acc == 1 else nxt] += 1
    empirical = counts / N
    assert torch.allclose(empirical, q, atol=0.01), empirical


def test_sampling_mode_runs(models, prompt):
    target, draft = models
    g = torch.Generator().manual_seed(0)
    out = speculative_generate(target, draft, prompt, max_new_tokens=25, gamma=3, temperature=0.8, generator=g)
    assert out.new_tokens == 25
