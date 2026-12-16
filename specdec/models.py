"""Model / tokenizer loading helpers."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_TARGET = "Qwen/Qwen3-8B"
DEFAULT_DRAFT = "Qwen/Qwen3-0.6B"


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(name: str, device: torch.device, dtype: torch.dtype | None = None):
    if dtype is None:
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(device)
    model.eval()
    return model


def load_tokenizer(name: str):
    return AutoTokenizer.from_pretrained(name)


def encode_chat(tokenizer, prompt: str, device: torch.device) -> torch.Tensor:
    """Apply the chat template (Qwen3 thinking mode disabled) and return input_ids [1, L]."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer(text, return_tensors="pt").input_ids.to(device)


def eos_ids(tokenizer, model) -> set[int]:
    ids = set()
    for src in (tokenizer.eos_token_id, getattr(model.generation_config, "eos_token_id", None)):
        if src is None:
            continue
        ids.update(src if isinstance(src, (list, tuple)) else [src])
    return ids
