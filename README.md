# specdec: Parallel Speculative Decoding for LLM Inference

A speculative decoding runtime for **Qwen3-8B** (target) with **Qwen3-0.6B** (draft), built step by step from a
reference implementation toward a C++ verification / KV-cache-rollback loop with draft–verify overlap, benchmarked
against vanilla vLLM on an NVIDIA A100.

> Status: **Phase 1 complete** (reference implementation + correctness tests). Results below are filled in only from
> measured runs.

## How speculative decoding works

Autoregressive decoding of a large model is memory-bandwidth bound: each step reads all 8B parameters to produce a
single token. Speculative decoding lets a small draft model propose `γ` tokens cheaply, then the target model scores
all of them in **one** forward pass:

1. **Draft**: the 0.6B model generates `γ` tokens autoregressively.
2. **Verify**: the 8B model runs once over those `γ` tokens and produces `γ+1` distributions.
3. **Accept**: keep the longest valid prefix (greedy: exact argmax match; sampling: accept `x` with probability
   `min(1, q(x)/p(x))`, otherwise resample from `norm(max(q − p, 0))`), plus one token from the target.
4. **Rollback**: drop the KV-cache entries of rejected draft tokens.

The output distribution is identical to sampling from the target alone (lossless).

## Roadmap

| Phase | Content | Status |
|---|---|---|
| 1 | Pure PyTorch reference: autoregressive baseline, sequential speculative decoding, greedy + rejection sampling, KV rollback | ✅ |
| 2 | C++/CUDA extension for verification + KV-cache rollback, fewer host–device syncs | ⏳ |
| 3 | Parallel draft/verify pipeline on separate CUDA streams | ⏳ |
| 4 | Benchmarks: tokens/s, TPOT, acceptance rate vs batch size and γ, compared to vLLM | ⏳ |

## Layout

```
specdec/
  sampling.py    # greedy verification and rejection sampling
  decoding.py    # autoregressive baseline + speculative decoding (batch size 1)
  models.py      # loading Qwen3 models / tokenizer
tests/           # CPU correctness tests on tiny random Qwen3 models (no downloads)
scripts/demo.py  # baseline vs speculative on one prompt
notebooks/colab.ipynb
```

## Running

Local (CPU, tests only):

```bash
pip install -r requirements.txt
python -m pytest -q
```

GPU (Colab A100): open `notebooks/colab.ipynb`, or

```bash
python scripts/demo.py --gamma 4 --max-new-tokens 256
```

## Correctness checks

- Greedy speculative output is token-for-token identical to the target's own greedy output for γ ∈ {1, 2, 4, 7}.
- With draft = target, every draft token is accepted.
- Rejection sampling reproduces the target distribution (60k-sample empirical test).

## Results

_To be added from A100 runs._

## References

- Leviathan, Kalman, Matias. *Fast Inference from Transformers via Speculative Decoding.* ICML 2023.
- Chen et al. *Accelerating Large Language Model Decoding with Speculative Sampling.* 2023.
- Liu et al. *PEARL: Parallel Speculative Decoding with Adaptive Draft Length.* 2024.
