"""Compare plain decoding vs speculative decoding on one prompt.

Example (Colab A100):
    python scripts/demo.py --gamma 4 --max-new-tokens 256
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from specdec import autoregressive_generate, speculative_generate  # noqa: E402
from specdec.models import (  # noqa: E402
    DEFAULT_DRAFT, DEFAULT_TARGET, encode_chat, eos_ids, load_model, load_tokenizer, pick_device,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default=DEFAULT_TARGET)
    ap.add_argument("--draft", default=DEFAULT_DRAFT)
    ap.add_argument("--gamma", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--prompt", default="Explain how a hash table works, with a short Python example.")
    ap.add_argument("--save", default=None, help="append a JSON line with the results to this file")
    args = ap.parse_args()

    device = pick_device()
    tok = load_tokenizer(args.target)
    target = load_model(args.target, device)
    draft = load_model(args.draft, device)
    ids = encode_chat(tok, args.prompt, device)
    stop = eos_ids(tok, target)

    # warm-up (CUDA kernels / allocator), not timed
    autoregressive_generate(target, ids, max_new_tokens=8, eos_ids=stop)
    speculative_generate(target, draft, ids, max_new_tokens=8, gamma=args.gamma, eos_ids=stop)

    g = torch.Generator(device=device).manual_seed(0)
    base = autoregressive_generate(target, ids, args.max_new_tokens, args.temperature, stop, g)
    g = torch.Generator(device=device).manual_seed(0)
    spec = speculative_generate(target, draft, ids, args.max_new_tokens, args.gamma, args.temperature, stop, g)

    prompt_len = ids.shape[1]
    print("=== speculative output ===")
    print(tok.decode(spec.tokens[0, prompt_len:], skip_special_tokens=True))
    print()
    print(f"baseline    : {base.new_tokens} tok in {base.elapsed_s:.2f}s -> {base.tokens_per_s:.1f} tok/s")
    print(f"speculative : {spec.new_tokens} tok in {spec.elapsed_s:.2f}s -> {spec.tokens_per_s:.1f} tok/s")
    print(f"speedup     : {spec.tokens_per_s / base.tokens_per_s:.2f}x")
    print(f"gamma={args.gamma}  rounds={spec.rounds}  mean accepted/round={spec.mean_accepted:.2f}"
          f"  acceptance rate={spec.mean_accepted / args.gamma:.1%}")
    same = torch.equal(base.tokens, spec.tokens) if args.temperature == 0 else None
    if same is not None:
        print(f"greedy outputs identical: {same}")

    if args.save:
        record = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "target": args.target, "draft": args.draft, "gamma": args.gamma,
            "temperature": args.temperature, "max_new_tokens": args.max_new_tokens,
            "baseline_tok_s": round(base.tokens_per_s, 2),
            "spec_tok_s": round(spec.tokens_per_s, 2),
            "speedup": round(spec.tokens_per_s / base.tokens_per_s, 3),
            "mean_accepted": round(spec.mean_accepted, 3),
            "greedy_identical": same,
        }
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        with open(args.save, "a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"saved -> {args.save}")


if __name__ == "__main__":
    main()
