from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

import torch
from huggingface_hub import HfApi, hf_hub_download


def _unique_keep_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def resolve_hf_weight_file(repo_id: str, preferred: Optional[List[str]] = None) -> Path:
    preferred = preferred or []
    candidates: List[str] = []
    files: List[str] = []

    try:
        files = HfApi().list_repo_files(repo_id)
    except Exception:
        files = []

    if files:
        for name in preferred:
            if name in files:
                candidates.append(name)
        for name in files:
            if name.lower().endswith((".pth", ".pt", ".ckpt", ".bin", ".safetensors")):
                candidates.append(name)
    else:
        candidates.extend(preferred)
        candidates.extend(["pytorch_model.bin", "model.safetensors", "model.pth", "model.pt"])

    for name in _unique_keep_order(candidates):
        try:
            return Path(hf_hub_download(repo_id=repo_id, filename=name))
        except Exception:
            continue

    raise FileNotFoundError(
        f"Could not resolve weight file for repo: {repo_id}. "
        f"Tried candidates: {candidates}"
    )


def load_state_dict(weight_path: Path) -> dict:
    suffix = weight_path.suffix.lower()
    if suffix == ".safetensors":
        try:
            from safetensors.torch import load_file as safetensors_load
        except Exception as exc:
            raise ImportError(
                "safetensors is required to load .safetensors weights. "
                "Install with: pip install safetensors"
            ) from exc
        state = safetensors_load(str(weight_path))
    else:
        state = torch.load(str(weight_path), map_location="cpu")

    if isinstance(state, dict):
        for key in ["state_dict", "model", "net", "weights"]:
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break

    if not isinstance(state, dict):
        raise ValueError(f"Unexpected weight format: {type(state)}")

    return state


def strip_prefix_if_present(state_dict: dict, prefixes: List[str]) -> dict:
    keys = list(state_dict.keys())
    for prefix in prefixes:
        if all(k.startswith(prefix) for k in keys):
            return {k[len(prefix):]: v for k, v in state_dict.items()}
    return state_dict
