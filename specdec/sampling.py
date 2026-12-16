"""Token sampling and speculative-decoding acceptance rules.

Reference: Leviathan et al., "Fast Inference from Transformers via Speculative
Decoding" (ICML 2023); Chen et al., "Accelerating LLM Decoding with Speculative
Sampling" (2023).
"""
from __future__ import annotations

import torch


def logits_to_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Convert logits [..., V] to probabilities. temperature == 0 means greedy (one-hot)."""
    logits = logits.float()
    if temperature == 0.0:
        probs = torch.zeros_like(logits)
        probs.scatter_(-1, logits.argmax(dim=-1, keepdim=True), 1.0)
        return probs
    return torch.softmax(logits / temperature, dim=-1)


def sample(probs: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Sample one token per row from probs [B, V]. Returns [B, 1]."""
    return torch.multinomial(probs, num_samples=1, generator=generator)


def verify_greedy(draft_tokens: torch.Tensor, target_logits: torch.Tensor) -> tuple[int, int]:
    """Greedy verification for batch size 1.

    draft_tokens:  [gamma]           tokens proposed by the draft model
    target_logits: [gamma + 1, V]    target logits at each draft position (+1 bonus)

    Returns (n_accepted, next_token): the longest prefix of draft_tokens that
    matches the target's argmax, and the target's token at the first mismatch
    (or the bonus token if everything was accepted).
    """
    target_argmax = target_logits.argmax(dim=-1)            # [gamma + 1]
    matches = (target_argmax[:-1] == draft_tokens).int()    # [gamma]
    # cumprod turns [1,1,0,1] into [1,1,0,0]; sum = length of the matching prefix
    n_accepted = int(matches.cumprod(dim=0).sum().item())
    next_token = int(target_argmax[n_accepted].item())
    return n_accepted, next_token


def verify_stochastic(
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[int, int]:
    """Speculative (rejection) sampling for batch size 1.

    draft_tokens: [gamma]
    draft_probs:  [gamma, V]        p(x) from the draft model
    target_probs: [gamma + 1, V]    q(x) from the target model

    Accept token x_i with probability min(1, q_i(x_i) / p_i(x_i)). On the first
    rejection, resample from norm(max(q_i - p_i, 0)). If all are accepted, sample
    a bonus token from q_gamma. The output distribution equals sampling from the
    target model alone.
    """
    gamma = draft_tokens.shape[0]
    idx = torch.arange(gamma, device=draft_tokens.device)
    p_x = draft_probs[idx, draft_tokens]
    q_x = target_probs[idx, draft_tokens]
    accept_prob = torch.clamp(q_x / p_x.clamp_min(1e-20), max=1.0)
    r = torch.rand(gamma, device=draft_tokens.device, generator=generator)
    accepted = (r < accept_prob).int()
    n_accepted = int(accepted.cumprod(dim=0).sum().item())

    if n_accepted == gamma:
        dist = target_probs[gamma]
    else:
        residual = (target_probs[n_accepted] - draft_probs[n_accepted]).clamp_min(0.0)
        total = residual.sum()
        # total == 0 only if q == p exactly, in which case rejection is impossible;
        # fall back to q for numerical safety.
        dist = residual / total if total > 0 else target_probs[n_accepted]
    next_token = int(sample(dist.unsqueeze(0), generator).item())
    return n_accepted, next_token
