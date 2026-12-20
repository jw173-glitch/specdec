"""Download model weights and verify every safetensors file can be opened.

Corrupted files (e.g. from an interrupted download) are deleted and fetched again.

    python scripts/download_models.py Qwen/Qwen3-8B Qwen/Qwen3-0.6B
"""
import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open


def is_valid(path: Path) -> bool:
    try:
        with safe_open(str(path), framework="pt") as f:
            f.keys()
        return True
    except Exception as e:  # noqa: BLE001
        print(f"  corrupted: {path.name} ({e})")
        return False


def tokenizer_ok(root: Path) -> bool:
    tj = root / "tokenizer.json"
    try:
        json.loads(tj.read_text())
        return True
    except Exception as e:  # noqa: BLE001
        print(f"  corrupted: tokenizer.json ({e})")
        return False


def fetch(repo: str, attempts: int = 3) -> None:
    for attempt in range(1, attempts + 1):
        root = Path(snapshot_download(repo))
        bad = [p for p in sorted(root.glob("*.safetensors")) if not is_valid(p)]
        if not tokenizer_ok(root):
            bad.append(root / "tokenizer.json")
        if not bad:
            size = sum(p.stat().st_size for p in root.glob("*.safetensors")) / 1e9
            print(f"OK  {repo}: {size:.1f} GB at {root}")
            return
        print(f"attempt {attempt}: re-downloading {len(bad)} file(s) of {repo}")
        for p in bad:
            hf_hub_download(repo, p.name, force_download=True)
    sys.exit(f"FAILED to get a valid copy of {repo}")


if __name__ == "__main__":
    for repo in sys.argv[1:] or ["Qwen/Qwen3-8B", "Qwen/Qwen3-0.6B"]:
        fetch(repo)
