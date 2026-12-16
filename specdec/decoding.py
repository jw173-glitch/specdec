"""Reference (pure PyTorch / Hugging Face) decoders, batch size 1.

This is the Phase-1 baseline: correct but not optimized. Later phases move the
verification + KV-cache rollback into C++ and overlap draft/target execution.

KV-cache convention used throughout: a model's cache holds KV for some prefix of
`tokens`. Each forward pass feeds exactly the tokens the cache has not seen yet
(`tokens[:, cache_len:]`), so prefill, normal decoding and catch-up after a
rollback are all the same code path.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
from transformers import DynamicCache

from .sampling import logits_to_probs, sample, verify_greedy, verify_stochastic


@dataclass
class GenerationResult:
    tokens: torch.Tensor                    # [1, prompt_len + new_tokens]
    new_tokens: int
    elapsed_s: float
    # speculative-only statistics
    rounds: int = 0
    accepted_per_round: list[int] = field(default_factory=list)

    @property
    def tokens_per_s(self) -> float:
        return self.new_tokens / self.elapsed_s if self.elapsed_s > 0 else float("nan")

    @property
    def mean_accepted(self) -> float:
        """Average number of draft tokens accepted per verification round."""
        if not self.accepted_per_round:
            return float("nan")
        return sum(self.accepted_per_round) / len(self.accepted_per_round)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _forward(model, tokens: torch.Tensor, cache: DynamicCache) -> torch.Tensor:
    """Feed the tokens the cache has not seen yet; return logits for those positions."""
    new = tokens[:, cache.get_seq_length():]
    return model(input_ids=new, past_key_values=cache, use_cache=True).logits


def _rollback(cache: DynamicCache, keep: int) -> None:
    """Drop cached KV beyond the first `keep` positions.

    Uses the negative-count form of `crop`, which works on transformers 4.x and 5.x.
    """
    extra = cache.get_seq_length() - keep
    if extra > 0:
        cache.crop(-extra)


def _is_done(tokens: torch.Tensor, prompt_len: int, max_new_tokens: int, eos_ids: set[int]) -> bool:
    n_new = tokens.shape[1] - prompt_len
    if n_new >= max_new_tokens:
        return True
    return bool(eos_ids) and n_new > 0 and int(tokens[0, -1]) in eos_ids


def _truncate_at_stop(tokens: torch.Tensor, prompt_len: int, max_new_tokens: int, eos_ids: set[int]) -> torch.Tensor:
    tokens = tokens[:, : prompt_len + max_new_tokens]
    if eos_ids:
        for i in range(prompt_len, tokens.shape[1]):
            if int(tokens[0, i]) in eos_ids:
                return tokens[:, : i + 1]
    return tokens


@torch.inference_mode()
def autoregressive_generate(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
    eos_ids: set[int] | None = None,
    generator: torch.Generator | None = None,
) -> GenerationResult:
    """Plain one-token-at-a-time decoding with a KV cache (the baseline)."""
    assert input_ids.shape[0] == 1, "reference implementation supports batch size 1"
    eos_ids = eos_ids or set()
    device = input_ids.device
    prompt_len = input_ids.shape[1]
    cache = DynamicCache()
    tokens = input_ids

    _sync(device)
    t0 = time.perf_counter()
    while not _is_done(tokens, prompt_len, max_new_tokens, eos_ids):
        logits = _forward(model, tokens, cache)[:, -1]
        next_tok = sample(logits_to_probs(logits, temperature), generator) if temperature > 0 else logits.argmax(-1, keepdim=True)
        tokens = torch.cat([tokens, next_tok], dim=1)
    _sync(device)
    elapsed = time.perf_counter() - t0

    return GenerationResult(tokens=tokens, new_tokens=tokens.shape[1] - prompt_len, elapsed_s=elapsed)


@torch.inference_mode()
def speculative_generate(
    target,
    draft,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    gamma: int = 4,
    temperature: float = 0.0,
    eos_ids: set[int] | None = None,
    generator: torch.Generator | None = None,
) -> GenerationResult:
    """Sequential speculative decoding: draft proposes `gamma` tokens, target verifies them in one pass."""
    assert input_ids.shape[0] == 1, "reference implementation supports batch size 1"
    assert gamma >= 1
    eos_ids = eos_ids or set()
    device = input_ids.device
    prompt_len = input_ids.shape[1]
    # Draft and target must agree on token ids; their embedding tables may be padded differently.
    vocab = min(target.config.vocab_size, draft.config.vocab_size)

    t_cache, d_cache = DynamicCache(), DynamicCache()
    tokens = input_ids
    accepted_per_round: list[int] = []

    _sync(device)
    t0 = time.perf_counter()
    while not _is_done(tokens, prompt_len, max_new_tokens, eos_ids):
        # ---- 1. draft phase: propose gamma tokens autoregressively ----
        drafted = tokens
        draft_probs = []
        for _ in range(gamma):
            d_logits = _forward(draft, drafted, d_cache)[0, -1, :vocab]
            p = logits_to_probs(d_logits, temperature)
            tok = p.argmax().view(1, 1) if temperature == 0 else sample(p.unsqueeze(0), generator)
            draft_probs.append(p)
            drafted = torch.cat([drafted, tok], dim=1)
        draft_tokens = drafted[0, tokens.shape[1]:]                      # [gamma]

        # ---- 2. verify phase: one target pass over all unseen tokens + drafts ----
        t_logits = _forward(target, drafted, t_cache)[0, -(gamma + 1):, :vocab]   # [gamma+1, V]
        if temperature == 0:
            n_acc, next_tok = verify_greedy(draft_tokens, t_logits)
        else:
            n_acc, next_tok = verify_stochastic(
                draft_tokens, torch.stack(draft_probs), logits_to_probs(t_logits, temperature), generator
            )
        accepted_per_round.append(n_acc)

        # ---- 3. commit accepted tokens + the target's correction/bonus token ----
        base_len = tokens.shape[1]
        next_t = torch.tensor([[next_tok]], device=device, dtype=tokens.dtype)
        tokens = torch.cat([tokens, draft_tokens[:n_acc].view(1, -1), next_t], dim=1)

        # ---- 4. KV-cache rollback: drop entries for rejected draft tokens ----
        # Valid KV covers tokens[:base_len + n_acc]; next_tok is fed on the next round.
        keep = base_len + n_acc
        _rollback(t_cache, keep)
        _rollback(d_cache, keep)
    _sync(device)
    elapsed = time.perf_counter() - t0

    tokens = _truncate_at_stop(tokens, prompt_len, max_new_tokens, eos_ids)
    return GenerationResult(
        tokens=tokens,
        new_tokens=tokens.shape[1] - prompt_len,
        elapsed_s=elapsed,
        rounds=len(accepted_per_round),
        accepted_per_round=accepted_per_round,
    )
