"""Pure-Python Stage 1 (ASR) and Stage 2 (Self-Read & Alignment) algorithms.

This module has zero GPU or deep-learning dependencies so all text merging,
self-read JSON parsing/salvage, bounded session sanitization, and strict
midpoint ASR alignment logic can run and be verified on any CPU machine.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

MEMORY_CONFIG: Dict[str, Dict[str, int]] = {
    "short": {"total_kf_budget": 128, "session_min": 16, "session_max": 32},
    "medium": {"total_kf_budget": 128, "session_min": 16, "session_max": 32},
    "long": {"total_kf_budget": 128, "session_min": 16, "session_max": 32},
}
ALLOWED_LABELS = ("short", "medium", "long")
DEFAULT_LABEL = "medium"

HEADER_H = 120
MIN_KF_PER_SESSION = 1
MAX_KF_PER_SESSION = 16
KFS_PER_CARD = 1
HEARD_MAX_CHARS = 400
TOPIC_MAX_CHARS = 100

_SENT_END_RE = re.compile(r"[。！？!?\.]+$")
_SOFT_PUNC_RE = re.compile(r"[，,；;：:]$")


def normalize_text(s: Any) -> str:
    """Normalize quotes and collapse consecutive whitespace."""
    s = str(s or "")
    s = s.replace("\u2019", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"')
    s = re.sub(r"\s+", " ", s).strip()
    return s


def fmt_hms(seconds: float) -> str:
    """Format seconds as ``HH:MM:SS.ss``."""
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds - h * 3600 - m * 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def fmt_hms_short(seconds: float) -> str:
    """Compact ``MM:SS`` or ``H:MM:SS`` string for Memory Card headers."""
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(round(seconds - h * 3600 - m * 60))
    if s == 60:
        s = 0
        m += 1
        if m == 60:
            m = 0
            h += 1
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def normalize_label(s: Any) -> str:
    """Normalize duration bucket strings into ``short`` / ``medium`` / ``long``."""
    s = str(s or "").strip().lower()
    if s in ALLOWED_LABELS:
        return s
    if s in {"sub", "subshort", "sshort"}:
        return "short"
    if s in {"med", "mid"}:
        return "medium"
    if s in {"long_video", "vlong", "verylong"}:
        return "long"
    return DEFAULT_LABEL


def infer_duration_label(duration_sec: Optional[float], fallback: str = "") -> str:
    """Infer Video-MME-style duration label from seconds if not already given."""
    fb = str(fallback or "").strip().lower()
    if fb in {"short", "medium", "long"}:
        return fb
    if duration_sec is None:
        return fb
    try:
        d = float(duration_sec)
    except Exception:
        return fb
    if d < 120:
        return "short"
    if d < 240:
        return "medium"
    return "long"


def iter_time_windows(
    duration_sec: float,
    chunk_sec: float = 30.0,
    overlap_sec: float = 0.0,
) -> List[Tuple[float, float]]:
    """Partition ``[0, duration_sec]`` into chunked ASR extraction windows."""
    duration_sec = max(0.0, float(duration_sec))
    chunk_sec = max(1.0, float(chunk_sec))
    overlap_sec = max(0.0, float(overlap_sec))
    if duration_sec <= 0:
        return [(0.0, 0.0)]
    step = max(0.1, chunk_sec - overlap_sec)
    windows: List[Tuple[float, float]] = []
    cur = 0.0
    while cur < duration_sec:
        st = cur
        ed = min(duration_sec, st + chunk_sec)
        if windows and st < windows[-1][1] and abs(ed - windows[-1][1]) < 1e-6:
            break
        windows.append((round(st, 4), round(ed, 4)))
        if ed >= duration_sec:
            break
        cur += step
    return windows


def _contains_cjk(s: str) -> bool:
    for ch in str(s or ""):
        if "\u4e00" <= ch <= "\u9fff":
            return True
    return False


def merge_timestamp_items_by_punc(
    items: List[Dict[str, Any]],
    max_gap_sec: float = 0.5,
    max_seg_sec: float = 6.0,
    max_tokens_per_seg: int = 25,
    split_on_soft_punc: bool = False,
) -> List[Dict[str, Any]]:
    """Merge word/token-level ASR timestamps into sentence-like utterances."""
    items = [x for x in items if normalize_text(x.get("text") or "")]
    if not items:
        return []

    merged: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    cur_tokens: List[str] = []
    cur_count = 0

    def flush() -> None:
        nonlocal cur, cur_tokens, cur_count
        if cur is None or not cur_tokens:
            cur = None
            cur_tokens = []
            cur_count = 0
            return

        is_cjk = any(_contains_cjk(t) for t in cur_tokens)
        text = "".join(cur_tokens) if is_cjk else " ".join(cur_tokens)
        text = normalize_text(text)

        cur["text"] = text
        cur["mid"] = round((float(cur["start"]) + float(cur["end"])) / 2.0, 4)
        cur["duration_sec"] = round(max(0.0, float(cur["end"]) - float(cur["start"])), 4)
        merged.append(cur)

        cur = None
        cur_tokens = []
        cur_count = 0

    for x in items:
        st = float(x.get("start", 0.0))
        ed = float(x.get("end", st))
        txt = normalize_text(x.get("text") or "")
        if not txt:
            continue

        if cur is None:
            cur = {"start": round(st, 4), "end": round(ed, 4)}
            cur_tokens = [txt]
            cur_count = 1
        else:
            prev_end = float(cur["end"])
            gap = max(0.0, st - prev_end)
            seg_len_if_merge = max(ed, prev_end) - float(cur["start"])

            should_break = (
                gap > max_gap_sec
                or seg_len_if_merge > max_seg_sec
                or cur_count >= max_tokens_per_seg
            )

            if should_break:
                flush()
                cur = {"start": round(st, 4), "end": round(ed, 4)}
                cur_tokens = [txt]
                cur_count = 1
            else:
                cur["end"] = round(max(ed, prev_end), 4)
                cur_tokens.append(txt)
                cur_count += 1

        if _SENT_END_RE.search(txt):
            flush()
        elif split_on_soft_punc and _SOFT_PUNC_RE.search(txt):
            flush()

    flush()

    for i, x in enumerate(merged):
        x["seg_id"] = i

    return merged


def asr_text_with_timestamps(segments: List[Dict[str, Any]], max_chars: int = 12000) -> str:
    """Format timestamped ASR segments for the Stage 2 self-read prompt."""
    if not segments:
        return "(no ASR available)"
    lines: List[str] = []
    total = 0
    for seg in segments:
        st = float(seg.get("start", 0.0) or 0.0)
        ed = float(seg.get("end", st) or st)
        txt = normalize_text(seg.get("text") or "")
        if not txt:
            continue
        line = f"[{st:.2f}-{ed:.2f}] {txt}"
        if total + len(line) + 1 > max_chars:
            lines.append("... (transcript truncated)")
            break
        lines.append(line)
        total += len(line) + 1
    return "\n".join(lines) if lines else "(no ASR available)"


def slice_asr_segments_by_window(
    segments: List[Dict[str, Any]],
    start_sec: float,
    end_sec: float,
) -> Tuple[List[Dict[str, Any]], str]:
    """Slice ASR segments using strict midpoint membership ``mid in [start_sec, end_sec)``.

    Guarantees disjoint assignment across contiguous sessions so zero speech
    leaks across adjacent Memory Cards.
    """
    out: List[Dict[str, Any]] = []
    parts: List[str] = []
    for seg in segments:
        st = float(seg.get("start", 0.0) or 0.0)
        ed = float(seg.get("end", st) or st)
        mid_raw = seg.get("mid")
        if mid_raw is None:
            mid = 0.5 * (st + ed)
        else:
            try:
                mid = float(mid_raw)
            except Exception:
                mid = 0.5 * (st + ed)
        if mid < start_sec or mid >= end_sec:
            continue
        txt = normalize_text(seg.get("text") or "")
        if not txt:
            continue
        out.append({"start": round(st, 4), "end": round(ed, 4), "text": txt})
        parts.append(txt)
    return out, normalize_text(" ".join(parts))


def strip_json_fences(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


def extract_json_object(s: str) -> str:
    s = strip_json_fences(s)
    start = s.find("{")
    if start < 0:
        return ""
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return ""


def salvage_truncated_sessions(raw: str) -> List[Dict[str, Any]]:
    """Recover well-formed session dicts from a truncated VLM JSON response."""
    s = strip_json_fences(raw or "")
    sessions: List[Dict[str, Any]] = []
    i = 0
    while i < len(s):
        j = s.find("{", i)
        if j < 0:
            break
        depth = 0
        end = -1
        in_str = False
        esc = False
        for k in range(j, len(s)):
            ch = s[k]
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = k
                    break
        if end < 0:
            i = j + 1
            continue
        block = s[j : end + 1]
        if '"start"' in block and '"end"' in block:
            try:
                obj = json.loads(block)
                if isinstance(obj, dict) and "start" in obj and "end" in obj:
                    sessions.append(obj)
            except Exception:
                pass
        i = end + 1
    return sessions


def parse_selfread_output(raw: str, duration_sec: float) -> List[Dict[str, Any]]:
    """Parse VLM self-read JSON output with truncated-JSON salvage fallback."""
    blob = extract_json_object(raw or "")
    sessions: List[Dict[str, Any]] = []
    if blob:
        try:
            obj = json.loads(blob)
            cand = obj.get("sessions") if isinstance(obj, dict) else None
            if isinstance(cand, list):
                sessions = cand
        except Exception:
            sessions = []

    if not sessions:
        salvaged = salvage_truncated_sessions(raw or "")
        if salvaged:
            sessions = salvaged

    if not sessions:
        return []

    parsed: List[Dict[str, Any]] = []
    for s in sessions:
        if not isinstance(s, dict):
            continue
        try:
            st = float(s.get("start", 0.0))
            ed = float(s.get("end", 0.0))
        except Exception:
            continue
        if not (ed > st):
            continue

        kfs_raw = s.get("keyframes")
        if kfs_raw is None:
            kfs_raw = s.get("display_keyframes") or s.get("retrieval_keyframes") or []
        kfs: List[float] = []
        if isinstance(kfs_raw, list):
            for v in kfs_raw:
                try:
                    kfs.append(float(v))
                except Exception:
                    pass

        parsed.append(
            {
                "start": max(0.0, st),
                "end": min(float(duration_sec), ed),
                "topic": normalize_text(s.get("topic") or ""),
                "summary": normalize_text(s.get("summary") or ""),
                "keyframes": kfs,
            }
        )
    return parsed


def _uniform_in_span(st: float, ed: float, n_target: int) -> List[float]:
    """Return ``n_target`` strictly increasing timestamps inside ``(st, ed)``."""
    if n_target <= 0:
        return []
    span = max(0.0, ed - st)
    if span <= 0.0:
        return [round(st, 6)] * n_target
    margin = span / (n_target + 1)
    pts = [round(st + (i + 1) * margin, 3) for i in range(n_target)]
    if len(set(pts)) == n_target and all(st < t < ed for t in pts):
        return pts
    pts6 = [round(st + (i + 1) * margin, 6) for i in range(n_target)]
    if len(set(pts6)) == n_target and all(st < t < ed for t in pts6):
        return pts6
    return [st + (i + 1) * margin for i in range(n_target)]


def sanitize_sessions(
    sessions: List[Dict[str, Any]],
    duration_sec: float,
    session_min: int = 16,
    session_max: int = 32,
    total_kf_budget: int = 128,
    min_kf_per_session: int = MIN_KF_PER_SESSION,
    max_kf_per_session: int = MAX_KF_PER_SESSION,
) -> List[Dict[str, Any]]:
    """Clean sessions and enforce bounded count, exact keyframe budget, and time spread.

    Hardened against infinite loops on ultra-short clips where millisecond
    rounding collisions previously prevented the keyframe count from advancing.
    """
    if not sessions or duration_sec <= 0:
        return []

    min_span = 0.5 if duration_sec >= 0.5 else max(1e-3, duration_sec * 0.1)

    cleaned = []
    for s in sessions:
        st = max(0.0, float(s.get("start", 0.0)))
        ed = min(float(duration_sec), float(s.get("end", 0.0)))
        if ed - st < min_span:
            continue
        cleaned.append({**s, "start": st, "end": ed})
    if not cleaned:
        return []
    cleaned.sort(key=lambda x: float(x["start"]))

    # Tile [0, duration_sec] with contiguous, non-overlapping spans
    fixed: List[Dict[str, Any]] = []
    cursor = 0.0
    min_step = min(0.1, max(1e-3, duration_sec / max(1, len(cleaned) * 4)))
    for s in cleaned:
        st = max(cursor, float(s["start"]))
        ed = min(float(duration_sec), max(st + min_step, float(s["end"])))
        if ed <= st:
            continue
        fixed.append({**s, "start": st, "end": ed})
        cursor = ed
    if not fixed:
        return []
    if fixed[-1]["end"] < duration_sec - 0.5 or fixed[-1]["end"] < duration_sec:
        fixed[-1]["end"] = float(duration_sec)

    # Enforce session count in [session_min, session_max]
    max_splits = max(0, session_min - len(fixed)) + 4
    splits_done = 0
    while len(fixed) < session_min and splits_done < max_splits:
        idx = max(range(len(fixed)), key=lambda i: fixed[i]["end"] - fixed[i]["start"])
        s = fixed[idx]
        if s["end"] - s["start"] <= 1e-6:
            break
        mid = (s["start"] + s["end"]) / 2.0
        left = {**s, "end": mid}
        right = {
            **s,
            "start": mid,
            "topic": s.get("topic", ""),
            "summary": s.get("summary", ""),
            "keyframes": [],
        }
        fixed = fixed[:idx] + [left, right] + fixed[idx + 1 :]
        splits_done += 1

    while len(fixed) > session_max:
        pair_idx = min(
            range(len(fixed) - 1),
            key=lambda i: (fixed[i]["end"] - fixed[i]["start"])
            + (fixed[i + 1]["end"] - fixed[i + 1]["start"]),
        )
        a, b = fixed[pair_idx], fixed[pair_idx + 1]
        merged = {
            "start": a["start"],
            "end": b["end"],
            "topic": a.get("topic") or b.get("topic") or "",
            "summary": (a.get("summary", "") + " " + b.get("summary", "")).strip(),
            "keyframes": list(a.get("keyframes") or []) + list(b.get("keyframes") or []),
        }
        fixed = fixed[:pair_idx] + [merged] + fixed[pair_idx + 2 :]

    # Clamp and deduplicate keyframes inside each session
    for s in fixed:
        st, ed = float(s["start"]), float(s["end"])
        kfs = []
        for v in s.get("keyframes") or []:
            try:
                t = float(v)
            except Exception:
                continue
            if st < t < ed:
                kfs.append(t)
        kfs = sorted(set(round(t, 3) for t in kfs if st < round(t, 3) < ed))
        if len(kfs) > max_kf_per_session:
            if max_kf_per_session == 1:
                kfs = [kfs[len(kfs) // 2]]
            else:
                idxs = [
                    round(i * (len(kfs) - 1) / (max_kf_per_session - 1))
                    for i in range(max_kf_per_session)
                ]
                kfs = [kfs[i] for i in idxs]
        s["keyframes"] = kfs

    requested_per_session = [len(s["keyframes"]) for s in fixed]

    def _add_uniform(s: Dict[str, Any], n_target: int) -> None:
        st, ed = float(s["start"]), float(s["end"])
        s["keyframes"] = _uniform_in_span(st, ed, n_target)

    for s in fixed:
        if len(s["keyframes"]) < min_kf_per_session:
            _add_uniform(s, min_kf_per_session)

    total_now = sum(len(s["keyframes"]) for s in fixed)

    # Trim excess keyframes from sessions with the most keyframes
    while total_now > total_kf_budget:
        candidates = [
            i for i, s in enumerate(fixed) if len(s["keyframes"]) > min_kf_per_session
        ]
        if not candidates:
            break
        idx = max(candidates, key=lambda i: len(fixed[i]["keyframes"]))
        kfs = fixed[idx]["keyframes"]
        if len(kfs) >= 2:
            gaps = []
            for j in range(len(kfs)):
                left_gap = kfs[j] - kfs[j - 1] if j > 0 else float("inf")
                right_gap = kfs[j + 1] - kfs[j] if j < len(kfs) - 1 else float("inf")
                gaps.append(min(left_gap, right_gap))
            drop_j = min(range(len(kfs)), key=lambda j: gaps[j])
            kfs.pop(drop_j)
        else:
            kfs.pop()
        total_now -= 1

    # Add keyframes up to total_kf_budget with strict stagnation/loop guard
    exhausted = set()
    max_add_iters = total_kf_budget * 4 + 64
    add_iters = 0
    while total_now < total_kf_budget and add_iters < max_add_iters:
        add_iters += 1
        candidates = [
            i
            for i, s in enumerate(fixed)
            if len(s["keyframes"]) < max_kf_per_session and i not in exhausted
        ]
        if not candidates:
            break
        idx = max(
            candidates,
            key=lambda i: (
                requested_per_session[i],
                fixed[i]["end"] - fixed[i]["start"],
            ),
        )
        s = fixed[idx]
        st, ed = float(s["start"]), float(s["end"])
        kfs = list(s["keyframes"])
        prev_len = len(kfs)
        bounds = [st] + kfs + [ed]
        gaps = [bounds[j + 1] - bounds[j] for j in range(len(bounds) - 1)]
        big = max(range(len(gaps)), key=lambda j: gaps[j])
        raw_mid = (bounds[big] + bounds[big + 1]) / 2.0
        new_t = round(raw_mid, 3)

        if st < new_t < ed and new_t not in kfs:
            kfs.append(new_t)
            s["keyframes"] = sorted(set(kfs))
        elif st < round(raw_mid, 6) < ed and round(raw_mid, 6) not in kfs:
            kfs.append(round(raw_mid, 6))
            s["keyframes"] = sorted(set(kfs))
        elif st < raw_mid < ed and raw_mid not in kfs:
            kfs.append(raw_mid)
            s["keyframes"] = sorted(set(kfs))
        else:
            # Uniformly re-space inside (st, ed) to avoid rounding collision stalls
            _add_uniform(s, prev_len + 1)

        new_total = sum(len(x["keyframes"]) for x in fixed)
        if new_total <= total_now:
            exhausted.add(idx)
        else:
            total_now = new_total

    # Enforce time-spread coverage and gap balance within each session
    for s in fixed:
        st_s, ed_s = float(s["start"]), float(s["end"])
        sess_len = max(1e-6, ed_s - st_s)
        kfs = s["keyframes"]
        if len(kfs) < 2:
            continue
        kf_span = max(kfs) - min(kfs)
        coverage = kf_span / sess_len
        gaps = [kfs[i + 1] - kfs[i] for i in range(len(kfs) - 1)]
        if min(gaps) <= 0:
            _add_uniform(s, len(kfs))
            continue
        gap_ratio = max(gaps) / max(min(gaps), 1e-6)
        if coverage < 0.5 or gap_ratio > 4.0:
            _add_uniform(s, len(kfs))

    return fixed


def fallback_uniform_sessions(
    duration_sec: float,
    num_sessions: int,
    total_kf_budget: int = 128,
) -> List[Dict[str, Any]]:
    """Last-resort uniform partitioning when VLM output cannot be parsed."""
    num_sessions = max(1, int(num_sessions))
    step = float(duration_sec) / num_sessions
    base = total_kf_budget // num_sessions
    extra = total_kf_budget - base * num_sessions
    per_session = [base + (1 if i < extra else 0) for i in range(num_sessions)]

    out: List[Dict[str, Any]] = []
    for i in range(num_sessions):
        st = i * step
        ed = duration_sec if i == num_sessions - 1 else (i + 1) * step
        n_kf = max(1, per_session[i])
        kfs = _uniform_in_span(st, ed, n_kf)
        out.append(
            {
                "start": round(st, 4),
                "end": round(ed, 4),
                "topic": "",
                "summary": "",
                "keyframes": kfs,
            }
        )
    return out
