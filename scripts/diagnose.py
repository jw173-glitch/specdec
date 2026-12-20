"""Two diagnostics for the Phase-1 results.

1. Per-forward latency: how long one draft step, one target step and one target
   verify pass (gamma+1 tokens) take. Tells us whether the draft is really cheap.
2. Greedy divergence: where the speculative output first differs from the
   baseline, and how close the target's top-2 logits are there (a near-tie means
   bf16 rounding, not a bug).

    python scripts/diagnose.py --gamma 4
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from specdec import autoregressive_generate, speculative_generate  # noqa: E402
from specdec.models import (  # noqa: E402
    DEFAULT_DRAFT, DEFAULT_TARGET, encode_chat, eos_ids, load_model, load_tokenizer, pick_device,
)


@torch.inference_mode()
def time_forward(model, prefix: torch.Tensor, n_new: int, iters: int = 30) -> float:
    """Median ms for one forward of `n_new` tokens on top of a cached `prefix`."""
    cache = DynamicCache()
    model(input_ids=prefix, past_key_values=cache, use_cache=True)
    L = cache.get_seq_length()
    step = prefix[:, -n_new:]
    times = []
    for _ in range(iters + 5):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(input_ids=step, past_key_values=cache, use_cache=True)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
        cache.crop(-(cache.get_seq_length() - L))  # roll back so every iteration sees the same length
    times = sorted(times[5:])
    return times[len(times) // 2]


@torch.inference_mode()
def top2_gap(model, tokens: torch.Tensor, pos: int) -> tuple[float, list[int]]:
    """Target logits predicting position `pos`, computed in one full pass (no cache)."""
    logits = model(input_ids=tokens[:, :pos]).logits[0, -1].float()
    top = torch.topk(logits, 2)
    return float(top.values[0] - top.values[1]), top.indices.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default=DEFAULT_TARGET)
    ap.add_argument("--draft", default=DEFAULT_DRAFT)
    ap.add_argument("--gamma", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--prompt", default="Explain how a hash table works, with a short Python example.")
    ap.add_argument("--save", default=None)
    args = ap.parse_args()

    device = pick_device()
    tok = load_tokenizer(args.target)
    target = load_model(args.target, device)
    draft = load_model(args.draft, device)
    ids = encode_chat(tok, args.prompt, device)
    stop = eos_ids(tok, target)

    # ---- 1. latency per forward pass, at a realistic context length ----
    base = autoregressive_generate(target, ids, args.max_new_tokens, eos_ids=stop)
    prefix = base.tokens[:, : ids.shape[1] + 128]
    t_step = time_forward(target, prefix, 1)
    t_verify = time_forward(target, prefix, args.gamma + 1)
    d_step = time_forward(draft, prefix, 1)
    round_ms = args.gamma * d_step + t_verify
    print("=== latency per forward (ms, median) ===")
    print(f"target 1 token          : {t_step:6.2f}")
    print(f"target {args.gamma + 1} tokens (verify) : {t_verify:6.2f}   ({t_verify / t_step:.2f}x of 1 token)")
    print(f"draft  1 token          : {d_step:6.2f}   ({d_step / t_step:.2f}x of target step)")
    print(f"one spec round ~ {args.gamma}*draft + verify = {round_ms:.1f} ms = {round_ms / t_step:.2f} target steps")
    print(f"break-even: need > {round_ms / t_step:.2f} tokens per round to beat baseline")

    # ---- 2. greedy divergence ----
    spec = speculative_generate(target, draft, ids, args.max_new_tokens, args.gamma, eos_ids=stop)
    a, b = base.tokens[0], spec.tokens[0]
    n = min(len(a), len(b))
    diff = (a[:n] != b[:n]).nonzero()
    print("\n=== greedy divergence ===")
    result = {"t_step_ms": t_step, "t_verify_ms": t_verify, "d_step_ms": d_step,
              "tokens_per_round": spec.mean_accepted + 1, "first_diff": None}
    if len(diff) == 0:
        print("outputs identical")
    else:
        pos = int(diff[0])
        gap, top_ids = top2_gap(target, base.tokens, pos)
        print(f"first difference at new token #{pos - ids.shape[1]} (of {n - ids.shape[1]})")
        print(f"baseline chose {tok.decode([int(a[pos])])!r}, speculative chose {tok.decode([int(b[pos])])!r}")
        print(f"target top-2 there: {[tok.decode([i]) for i in top_ids]}, logit gap = {gap:.4f}")
        print("-> near-tie (bf16 rounding), not a bug" if gap < 0.25 else "-> large gap: likely a real bug, investigate")
        result.update(first_diff=pos - ids.shape[1], top2_gap=gap)

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        with open(args.save, "a") as f:
            f.write(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in result.items()}) + "\n")
        print(f"saved -> {args.save}")


if __name__ == "__main__":
    main()
