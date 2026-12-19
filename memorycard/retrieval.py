"""Stage 3 pure-Python retrieval helpers, 3-tier resolution allocation & Eq. (13) budget."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from memorycard.pipeline import HEADER_H

# Verified EMNLP 2026 Table 12 resolution allocation configurations
RESOLUTION_CONFIGS: Dict[str, Dict[str, Any]] = {
    "R1": {"high": 8, "mid": 0, "low": 0, "qwen3_visual_tokens": 2760, "videomme": 60.4, "mlvu": 63.5, "lvb": 56.6},
    "R2": {"high": 6, "mid": 8, "low": 0, "qwen3_visual_tokens": 2800, "videomme": 62.6, "mlvu": 65.1, "lvb": 58.3},
    "R3": {"high": 4, "mid": 16, "low": 0, "qwen3_visual_tokens": 2840, "videomme": 63.8, "mlvu": 65.9, "lvb": 59.2},
    "R4": {"high": 4, "mid": 8, "low": 32, "qwen3_visual_tokens": 2852, "videomme": 64.7, "mlvu": 66.5, "lvb": 60.1},
    "R5": {"high": 2, "mid": 16, "low": 32, "qwen3_visual_tokens": 2892, "videomme": 64.0, "mlvu": 66.1, "lvb": 59.5},
    "R6": {"high": 0, "mid": 16, "low": 64, "qwen3_visual_tokens": 2944, "videomme": 61.9, "mlvu": 64.8, "lvb": 57.7},
}

_VIDEOMME_PREFIX = (
    "Select the best answer to the following multiple-choice question based on the "
    "video and the subtitles. Respond with only the letter (A, B, C, or D) of the "
    "correct option.\n"
)

_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")


@dataclass
class AllocationResult:
    """Output of 3-tier multi-resolution Memory Card allocation."""

    images: List[Image.Image]
    selected_indices: List[int]
    ranked_indices: List[int]
    tier_by_index: Dict[int, str]
    visual_tmp: List[Optional[Image.Image]]
    budget: Dict[str, Any]
    temporal_order: bool


def extract_question(text: str, task: str) -> str:
    """Extract the bare question string from a benchmark prompt."""
    task_l = (task or "").lower()
    if task_l == "videomme":
        if text.startswith(_VIDEOMME_PREFIX):
            return text[len(_VIDEOMME_PREFIX) :].split("\n")[0].strip()
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        return lines[1] if len(lines) > 1 else (lines[0] if lines else "")
    if task_l == "videomme_w_subtitle":
        lines = text.split("\n")
        return lines[-6].strip() if len(lines) >= 6 else text.strip()
    if "longvideobench" in task_l:
        return text.split("\n")[0].strip()
    if "mlvu" in task_l:
        for ln in text.split("\n"):
            s = ln.strip()
            if not s or s == "Only give the best option." or s.startswith("Best option"):
                continue
            if s.lower().startswith("question:"):
                return s[len("question:") :].strip()
            return s
        return text.strip()
    raise ValueError(f"Unsupported task: {task!r}")


def strip_card_header(img_arr: np.ndarray, header_h: int = HEADER_H) -> np.ndarray:
    """Strip the ``header_h`` dark header strip (used by LongVideoBench retrieval)."""
    if img_arr.ndim >= 2 and img_arr.shape[0] > header_h + 10:
        return img_arr[header_h:]
    return img_arr


def compute_visual_token_budget(
    high_n: int = 4,
    mid_n: int = 8,
    low_n: int = 32,
    baseline_high_frames: int = 8,
    baseline_tokens: int = 2760,
) -> Dict[str, Any]:
    """Compute Eq. (13) visual-token equivalence for ``N_h H + N_m M + N_l L`` cards.

    High = ``(W/2, H/2)`` -> weight ``1.0``
    Mid  = ``(W/4, H/4)`` -> weight ``1/4`` (``0.25``)
    Low  = ``(W/8, H/8)`` -> weight ``1/16`` (``0.0625``)
    """
    high_n = max(0, int(high_n))
    mid_n = max(0, int(mid_n))
    low_n = max(0, int(low_n))
    total_cards = high_n + mid_n + low_n
    high_equiv = high_n * 1.0 + mid_n * 0.25 + low_n * 0.0625
    coverage_multiplier = total_cards / max(1, baseline_high_frames)

    # Exact Qwen3-VL Table 12 measurement when matching a published preset,
    # otherwise proportional to high_equiv + small per-image framing overhead.
    measured_tokens = None
    for cfg in RESOLUTION_CONFIGS.values():
        if (cfg["high"], cfg["mid"], cfg["low"]) == (high_n, mid_n, low_n):
            measured_tokens = cfg["qwen3_visual_tokens"]
            break
    if measured_tokens is None:
        per_high = baseline_tokens / max(1, baseline_high_frames)
        # Overhead ~2.55 extra boundary tokens per card beyond baseline_high_frames
        overhead = max(0.0, (total_cards - baseline_high_frames) * 2.55)
        measured_tokens = int(round(high_equiv * per_high + overhead))

    token_delta_pct = 100.0 * (measured_tokens - baseline_tokens) / max(1, baseline_tokens)
    return {
        "high_frames": high_n,
        "mid_frames": mid_n,
        "low_frames": low_n,
        "total_cards": total_cards,
        "high_res_equivalents": round(high_equiv, 4),
        "baseline_high_frames": baseline_high_frames,
        "coverage_multiplier": round(coverage_multiplier, 2),
        "estimated_visual_tokens": measured_tokens,
        "baseline_visual_tokens": baseline_tokens,
        "token_overhead_pct": round(token_delta_pct, 2),
    }


def select_cards_with_gumbel(
    scores: Sequence[float],
    tau: float = 0.8,
    use_gumbel: bool = False,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Rank candidate cards by softmax(scores / tau) with optional Gumbel-Max sampling."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        return np.array([], dtype=np.int64)
    scaled = arr / max(1e-6, float(tau))
    scaled = scaled - np.max(scaled)
    exp_s = np.exp(scaled)
    probs = exp_s / np.sum(exp_s)
    if use_gumbel:
        rng = np.random.default_rng(seed)
        u = rng.random(arr.size)
        gumbel = -np.log(-np.log(u + 1e-10) + 1e-10)
        ranking_scores = np.log(probs + 1e-12) + gumbel
    else:
        ranking_scores = probs
    return np.argsort(-ranking_scores, kind="mergesort")


def allocate_multires_cards(
    pool: np.ndarray,
    indices: Sequence[int],
    high_frames: int = 4,
    mid_frames: int = 8,
    low_frames: int = 32,
    temporal_order: bool = True,
) -> AllocationResult:
    """Apply 3-tier resolution scaling (W/2, W/4, W/8) and optional chronological reordering."""
    n = len(pool)
    if n == 0:
        return AllocationResult(
            images=[],
            selected_indices=[],
            ranked_indices=[],
            tier_by_index={},
            visual_tmp=[],
            budget=compute_visual_token_budget(0, 0, 0),
            temporal_order=temporal_order,
        )

    pil_pool = [
        v.convert("RGB") if isinstance(v, Image.Image) else Image.fromarray(v).convert("RGB")
        for v in pool
    ]
    width, height = pil_pool[0].size

    w_high, h_high = max(1, width // 2), max(1, height // 2)
    w_mid, h_mid = max(1, width // 4), max(1, height // 4)
    w_low, h_low = max(1, width // 8), max(1, height // 8)

    ranked_valid: List[int] = []
    seen = set()
    for raw_idx in indices:
        idx = int(raw_idx)
        if 0 <= idx < n and idx not in seen:
            seen.add(idx)
            ranked_valid.append(idx)

    visual_tmp: List[Optional[Image.Image]] = [None] * n
    tier_by_index: Dict[int, str] = {}

    hi_slice = ranked_valid[:high_frames]
    mid_slice = ranked_valid[high_frames : high_frames + mid_frames]
    low_slice = ranked_valid[high_frames + mid_frames : high_frames + mid_frames + low_frames]

    for idx in hi_slice:
        visual_tmp[idx] = pil_pool[idx].resize((w_high, h_high), Image.Resampling.LANCZOS)
        tier_by_index[idx] = "HIGH"
    for idx in mid_slice:
        visual_tmp[idx] = pil_pool[idx].resize((w_mid, h_mid), Image.Resampling.LANCZOS)
        tier_by_index[idx] = "MID"
    for idx in low_slice:
        visual_tmp[idx] = pil_pool[idx].resize((w_low, h_low), Image.Resampling.LANCZOS)
        tier_by_index[idx] = "LOW"

    picked_ranked = hi_slice + mid_slice + low_slice
    if temporal_order:
        selected_indices = [i for i, v in enumerate(visual_tmp) if v is not None]
        images = [visual_tmp[i] for i in selected_indices if visual_tmp[i] is not None]
    else:
        selected_indices = list(picked_ranked)
        images = [visual_tmp[i] for i in selected_indices if visual_tmp[i] is not None]

    budget = compute_visual_token_budget(len(hi_slice), len(mid_slice), len(low_slice))
    return AllocationResult(
        images=images,
        selected_indices=selected_indices,
        ranked_indices=picked_ranked,
        tier_by_index=tier_by_index,
        visual_tmp=visual_tmp,
        budget=budget,
        temporal_order=temporal_order,
    )


def _tokenize_for_mock(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


def mock_score_cards(
    question: str,
    card_records: Sequence[Dict[str, Any]],
    pool_images: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Deterministic zero-GPU multi-modal relevance scorer for demos & tests.

    Combines lexical overlap against each card's topic, visual summary, and
    midpoint-aligned ASR snippet with a lightweight visual contrast/color cue
    from the rendered card array.
    """
    q_tokens = set(_tokenize_for_mock(question))
    scores = np.zeros(len(card_records), dtype=np.float64)
    for i, rec in enumerate(card_records):
        topic_toks = set(_tokenize_for_mock(rec.get("topic", "")))
        summary_toks = set(_tokenize_for_mock(rec.get("summary", "")))
        heard_toks = set(_tokenize_for_mock(rec.get("heard", "")))
        tag_toks = set(_tokenize_for_mock(" ".join(rec.get("tags", []))))

        topic_hits = len(q_tokens & topic_toks)
        summary_hits = len(q_tokens & summary_toks)
        heard_hits = len(q_tokens & heard_toks)
        tag_hits = len(q_tokens & tag_toks)

        # Weighted multi-modal match score
        score = 3.0 * topic_hits + 2.0 * summary_hits + 1.5 * heard_hits + 1.0 * tag_hits
        if pool_images is not None and i < len(pool_images):
            # Subtle deterministic visual diversity tie-breaker from frame body
            body = strip_card_header(pool_images[i])
            visual_energy = float(np.std(body)) / 255.0
            score += 0.05 * visual_energy
        scores[i] = score
    return scores
