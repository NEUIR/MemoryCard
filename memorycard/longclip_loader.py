"""Lazy, environment-configurable loader for LongCLIP.

Centralizes LongCLIP path resolution and model loading so that:
  1. Importing any ``lmms_eval.models.*_w_cards_*`` wrapper never fails on CPU
     or when LongCLIP weights are not yet present on disk.
  2. All 9 MemoryCard evaluation wrappers honor the same environment variables:
       - ``LONGCLIP_REPO``  : path to the cloned ``Long-CLIP`` repository
       - ``LONGCLIP_MODEL`` : path to a ``.pt`` checkpoint or checkpoint directory
                              (preferred, matching ``run_step3_eval_cards.sh``)
       - ``LONGCLIP_CKPT``  : backwards-compatible fallback for MLVU scripts
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

DEFAULT_LONGCLIP_REPO = "/Long-CLIP-main"
DEFAULT_LONGCLIP_CKPT_CANDIDATES = ("longclip-L.pt", "longclip-B.pt", "longclip.pt")

_LONGCLIP_CACHE: Dict[Tuple[str, str, str], Tuple[Any, Any, Any]] = {}


def resolve_longclip_paths(
    env: Optional[Mapping[str, str]] = None,
    repo: Optional[str] = None,
    ckpt: Optional[str] = None,
) -> Tuple[str, str]:
    """Resolve ``(repo_dir, ckpt_arg)`` with clear environment variable precedence.

    Precedence for checkpoint path:
      explicit ``ckpt`` > ``LONGCLIP_MODEL`` > ``LONGCLIP_CKPT`` >
      ``<repo>/checkpoints/LongCLIP-L``.
    """
    environ = os.environ if env is None else env
    resolved_repo = (
        repo
        or environ.get("LONGCLIP_REPO", "").strip()
        or DEFAULT_LONGCLIP_REPO
    )
    resolved_ckpt = (
        ckpt
        or environ.get("LONGCLIP_MODEL", "").strip()
        or environ.get("LONGCLIP_CKPT", "").strip()
        or os.path.join(resolved_repo, "checkpoints", "LongCLIP-L")
    )
    return resolved_repo, resolved_ckpt


def resolve_longclip_ckpt(ckpt_arg: str) -> str:
    """Resolve either a ``.pt`` checkpoint file or a directory containing one."""
    p = Path(ckpt_arg)
    if p.is_file() and p.suffix == ".pt":
        return str(p)
    if p.is_dir():
        for cand in DEFAULT_LONGCLIP_CKPT_CANDIDATES:
            q = p / cand
            if q.is_file():
                return str(q)
        pts = sorted(p.glob("*.pt"))
        if pts:
            return str(pts[0])
    raise FileNotFoundError(
        f"Could not resolve LongCLIP checkpoint from '{ckpt_arg}'. "
        "Set environment variable LONGCLIP_MODEL (or LONGCLIP_CKPT) to a .pt file "
        "or a directory containing longclip-L.pt / longclip-B.pt."
    )


def load_longclip_lazy(
    device: Optional[str] = None,
    repo: Optional[str] = None,
    ckpt: Optional[str] = None,
) -> Tuple[Any, Any, Any]:
    """Lazily import ``model.longclip`` and load weights on first invocation.

    Returns ``(longclip_module, clip_model, clip_processor)`` and caches the
    loaded triple by ``(repo, resolved_ckpt, device)``.
    """
    if device is None:
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"

    repo_dir, ckpt_arg = resolve_longclip_paths(repo=repo, ckpt=ckpt)
    if not Path(repo_dir).is_dir():
        raise FileNotFoundError(
            f"LongCLIP repository directory not found: '{repo_dir}'. "
            "Clone https://github.com/beichenzbc/Long-CLIP and set LONGCLIP_REPO."
        )
    resolved_ckpt = resolve_longclip_ckpt(ckpt_arg)

    cache_key = (str(Path(repo_dir).resolve()), str(Path(resolved_ckpt).resolve()), str(device))
    if cache_key in _LONGCLIP_CACHE:
        return _LONGCLIP_CACHE[cache_key]

    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)

    longclip_mod = importlib.import_module("model.longclip")
    clip_model, clip_processor = longclip_mod.load(resolved_ckpt, device=device)
    _LONGCLIP_CACHE[cache_key] = (longclip_mod, clip_model, clip_processor)
    return longclip_mod, clip_model, clip_processor


def reset_longclip_cache() -> None:
    """Clear the cached LongCLIP model instances (primarily for testing)."""
    _LONGCLIP_CACHE.clear()
