"""Zero-GPU end-to-end MemoryCard quickstart demo (<2s on CPU, 0 API keys, 0 ffmpeg)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from memorycard.cards import (
    dump_retrieval_overview,
    get_font,
    list_pool_cards,
    load_cards_as_ndarray,
    render_keyframe_card,
)
from memorycard.pipeline import (
    HEADER_H,
    MEMORY_CONFIG,
    asr_text_with_timestamps,
    fmt_hms_short,
    infer_duration_label,
    merge_timestamp_items_by_punc,
    parse_selfread_output,
    sanitize_sessions,
    slice_asr_segments_by_window,
)
from memorycard.retrieval import (
    allocate_multires_cards,
    extract_question,
    mock_score_cards,
    select_cards_with_gumbel,
)

SYNTHETIC_SCENES: List[Dict[str, Any]] = [
    {
        "topic": "Laboratory Safety Briefing",
        "summary": "Instructor checks goggles, gloves, and fume hood sash height.",
        "speech": "Welcome to the analytical chemistry lab. Always wear safety goggles and nitrile gloves before opening reagents.",
        "color": (44, 72, 118),
        "accent": (122, 184, 255),
        "label": "SAFETY CHECK",
        "kfs": 6,
        "tags": ["safety", "goggles", "gloves", "fume", "hood"],
    },
    {
        "topic": "Glassware & Apparatus Setup",
        "summary": "Burette clamped vertically above a 250 mL Erlenmeyer flask.",
        "speech": "Mount the fifty milliliter burette onto the ring stand and rinse the tip with distilled water.",
        "color": (40, 92, 98),
        "accent": (110, 224, 212),
        "label": "BURETTE SETUP",
        "kfs": 8,
        "tags": ["burette", "flask", "glassware", "stand"],
    },
    {
        "topic": "Reagent Preparation",
        "summary": "Student pipettes sodium hydroxide standard into volumetric flask.",
        "speech": "Measure exactly twenty five milliliters of zero point one molar sodium hydroxide solution.",
        "color": (56, 86, 62),
        "accent": (152, 230, 148),
        "label": "0.1M NaOH PREP",
        "kfs": 7,
        "tags": ["reagent", "pipette", "sodium", "hydroxide", "molar"],
    },
    {
        "topic": "Acid-Base Titration Start",
        "summary": "Clear drops fall from burette into swirling acidic solution.",
        "speech": "Open the stopcock slowly to add titrant drop by drop while swirling the flask continuously.",
        "color": (72, 78, 128),
        "accent": (176, 184, 255),
        "label": "TITRATION START",
        "kfs": 9,
        "tags": ["titration", "stopcock", "acid", "swirling"],
    },
    {
        "topic": "pH Indicator Color Shift",
        "summary": "Phenolphthalein turns pale pink at equivalence point 24.6 mL.",
        "speech": "Notice the sudden pale pink equivalence point at twenty four point six milliliters using phenolphthalein indicator.",
        "color": (146, 52, 102),
        "accent": (255, 168, 214),
        "label": "PINK ENDPOINT 24.6 mL",
        "kfs": 12,
        "tags": ["phenolphthalein", "pink", "equivalence", "24.6", "indicator", "color"],
    },
    {
        "topic": "Microscope Calibration",
        "summary": "Objective turret rotates from 10x to 40x over stage micrometer.",
        "speech": "Center the stage micrometer and rotate the nosepiece to the forty times objective lens.",
        "color": (62, 66, 92),
        "accent": (182, 194, 240),
        "label": "40X OBJECTIVE",
        "kfs": 7,
        "tags": ["microscope", "calibration", "40x", "lens", "micrometer"],
    },
    {
        "topic": "Onion Cell Slide Inspection",
        "summary": "Stained epidermal cells show clear rectangular walls and nuclei.",
        "speech": "Under iodine stain, we count twelve distinct rectangular onion epidermal cells across the field.",
        "color": (108, 78, 44),
        "accent": (248, 206, 128),
        "label": "CELL WALLS x12",
        "kfs": 8,
        "tags": ["onion", "cell", "slide", "iodine", "nuclei"],
    },
    {
        "topic": "Centrifuge Rotor Balancing",
        "summary": "Paired microcentrifuge tubes placed opposite each other in rotor.",
        "speech": "Place equal mass tubes diametrically opposite inside the rotor before spinning at six thousand rpm.",
        "color": (52, 82, 114),
        "accent": (132, 208, 255),
        "label": "6000 RPM BALANCE",
        "kfs": 7,
        "tags": ["centrifuge", "rotor", "balance", "6000", "rpm"],
    },
    {
        "topic": "Thermal Bath Heating Curve",
        "summary": "Digital probe displays water bath climbing steadily to 65 C.",
        "speech": "The PID water bath ramps smoothly from twenty five to sixty five degrees Celsius over three minutes.",
        "color": (138, 66, 42),
        "accent": (255, 174, 120),
        "label": "TEMP 65.0 C",
        "kfs": 8,
        "tags": ["thermal", "bath", "temperature", "65", "celsius", "heating"],
    },
    {
        "topic": "Spectrophotometer Baseline",
        "summary": "Blank quartz cuvette inserted to zero absorbance across spectrum.",
        "speech": "Wipe the quartz cuvette sides and press auto zero to calibrate the spectrophotometer blank baseline.",
        "color": (42, 74, 102),
        "accent": (124, 212, 244),
        "label": "BLANK ZERO 0.000",
        "kfs": 7,
        "tags": ["spectrophotometer", "cuvette", "baseline", "blank"],
    },
    {
        "topic": "Absorbance Peak Measurement",
        "summary": "Plot highlights sharp crimson dye absorbance peak at 540 nm.",
        "speech": "The spectrophotometer records a sharp absorbance peak of zero point eight four at five hundred forty nanometers.",
        "color": (124, 40, 56),
        "accent": (255, 134, 152),
        "label": "PEAK 540 nm (0.84)",
        "kfs": 11,
        "tags": ["absorbance", "peak", "540", "nm", "0.84", "spectrophotometer", "wavelength"],
    },
    {
        "topic": "Gel Electrophoresis Loading",
        "summary": "Micropipette dispenses blue DNA ladder into agarose lane one.",
        "speech": "Steady the pipette tip above lane one and slowly release ten microliters of blue DNA ladder.",
        "color": (42, 62, 124),
        "accent": (136, 178, 255),
        "label": "GEL LANE 1 LADDER",
        "kfs": 9,
        "tags": ["gel", "electrophoresis", "dna", "ladder", "pipette"],
    },
    {
        "topic": "UV Transilluminator Banding",
        "summary": "Glowing fluorescent DNA bands appear at 500 bp and 1200 bp.",
        "speech": "Under ultraviolet illumination, crisp bands resolve at five hundred base pairs and twelve hundred base pairs.",
        "color": (78, 44, 124),
        "accent": (204, 154, 255),
        "label": "UV BANDS 500/1200bp",
        "kfs": 8,
        "tags": ["uv", "bands", "500", "1200", "fluorescent"],
    },
    {
        "topic": "Data Table Verification",
        "summary": "Whiteboard lists three replicate runs with R-squared 0.998.",
        "speech": "Cross check all three replicate trials on the whiteboard; linear regression yields R squared zero point nine nine eight.",
        "color": (54, 82, 76),
        "accent": (146, 228, 204),
        "label": "R^2 = 0.998 CHECK",
        "kfs": 7,
        "tags": ["table", "whiteboard", "regression", "0.998", "replicates"],
    },
    {
        "topic": "Chemical Waste Disposal",
        "summary": "Neutralized aqueous solution poured into labeled carboy container.",
        "speech": "Verify neutral pH before pouring aqueous solutions into the designated non-halogenated waste carboy.",
        "color": (92, 74, 48),
        "accent": (236, 198, 126),
        "label": "WASTE CARBOY",
        "kfs": 7,
        "tags": ["waste", "disposal", "carboy", "neutral"],
    },
    {
        "topic": "Summary & Key Findings",
        "summary": "Instructor reviews endpoint volume and wavelength peak on summary slide.",
        "speech": "In summary, titration reached equivalence at twenty four point six milliliters and dye peaked at five hundred forty nanometers.",
        "color": (48, 58, 78),
        "accent": (166, 200, 248),
        "label": "LAB SUMMARY",
        "kfs": 7,
        "tags": ["summary", "findings", "conclusions"],
    },
]

DEMO_VIDEOMME_PROMPT = (
    "Select the best answer to the following multiple-choice question based on the "
    "video and the subtitles. Respond with only the letter (A, B, C, or D) of the "
    "correct option.\n"
    "At what wavelength does the spectrophotometer record the sharp absorbance peak?\n"
    "A. 420 nm\n"
    "B. 540 nm\n"
    "C. 650 nm\n"
    "D. 710 nm\n"
    "Answer with the option's letter from the given choices directly."
)


def _draw_synthetic_frame(
    scene: Dict[str, Any],
    scene_idx: int,
    kf_idx: int,
    total_kfs: int,
    ts_sec: float,
    duration_sec: float,
    size: Tuple[int, int] = (640, 360),
) -> Image.Image:
    """Render a crisp, visually distinct synthetic RGB video frame using Pillow."""
    w, h = size
    base_rgb = scene["color"]
    accent_rgb = scene["accent"]

    # Smooth subtle horizontal gradient so each frame looks realistic & visually varied
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    shift = (kf_idx - total_kfs / 2.0) * 4.0
    x_grad = np.linspace(-18.0, 18.0, w, dtype=np.float32)[None, :]
    y_grad = np.linspace(-10.0, 14.0, h, dtype=np.float32)[:, None]
    for c in range(3):
        channel = np.clip(base_rgb[c] + x_grad + y_grad + shift, 0, 255)
        arr[:, :, c] = channel.astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Geometric visual motif varying across scenes and keyframe stages
    cx = int(w * (0.22 + 0.56 * ((kf_idx + 1) / (total_kfs + 1))))
    cy = int(h * 0.54)
    r = 46 + (scene_idx % 4) * 8
    motif = scene_idx % 4
    if motif == 0:
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=accent_rgb, width=5)
        draw.ellipse([cx - r // 2, cy - r // 2, cx + r // 2, cy + r // 2], fill=accent_rgb)
    elif motif == 1:
        draw.rectangle([cx - r, cy - r // 2, cx + r, cy + r // 2], outline=accent_rgb, width=5)
        draw.line([cx - r, cy, cx + r, cy], fill=accent_rgb, width=3)
    elif motif == 2:
        # Mini spectral curve / bar motif
        for b in range(7):
            bx = 90 + b * 70
            bh = 35 + ((b * 37 + scene_idx * 23 + kf_idx * 17) % 130)
            draw.rectangle([bx, h - 70 - bh, bx + 42, h - 70], fill=accent_rgb)
    else:
        pts = [(cx, cy - r), (cx + r, cy + r // 2), (cx - r, cy + r // 2)]
        draw.polygon(pts, outline=accent_rgb, fill=None)
        draw.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=accent_rgb)

    # Top-left scene pill + timestamp badge
    badge_font = get_font(18, bold=True)
    sub_font = get_font(15, bold=False)
    draw.rectangle([20, 18, w - 20, 62], fill=(16, 20, 28))
    draw.text(
        (32, 28),
        f"SCENE {scene_idx + 1:02d}  |  {scene['label']}  |  t = {fmt_hms_short(ts_sec)}",
        fill=accent_rgb,
        font=badge_font,
    )
    draw.text(
        (24, h - 54),
        scene["summary"][:76],
        fill=(242, 246, 252),
        font=sub_font,
    )

    # Bottom video timeline progress bar
    bar_y0, bar_y1 = h - 18, h - 8
    draw.rectangle([20, bar_y0, w - 20, bar_y1], fill=(22, 26, 34))
    prog_x = 20 + int((w - 40) * min(1.0, max(0.0, ts_sec / max(1e-6, duration_sec))))
    draw.rectangle([20, bar_y0, prog_x, bar_y1], fill=accent_rgb)
    return img


def build_synthetic_episode(duration_sec: float = 360.0) -> Dict[str, Any]:
    """Build a deterministic 6-minute synthetic multi-modal video episode in memory."""
    n_scenes = len(SYNTHETIC_SCENES)
    seg_len = duration_sec / n_scenes

    word_items: List[Dict[str, Any]] = []
    selfread_sessions: List[Dict[str, Any]] = []

    for idx, sc in enumerate(SYNTHETIC_SCENES):
        st = round(idx * seg_len, 3)
        ed = round(duration_sec if idx == n_scenes - 1 else (idx + 1) * seg_len, 3)

        # Spread keyframes smoothly across (st, ed)
        n_kf = int(sc["kfs"])
        step = (ed - st) / (n_kf + 1)
        kfs = [round(st + (k + 1) * step, 3) for k in range(n_kf)]
        selfread_sessions.append(
            {
                "start": st,
                "end": ed,
                "topic": sc["topic"],
                "summary": sc["summary"],
                "keyframes": kfs,
            }
        )

        # Create word-level ASR tokens strictly within (st + 1.0, ed - 1.0)
        words = sc["speech"].split()
        w_start = st + 1.2
        w_span = max(2.0, (ed - st) - 2.4)
        per_word = min(0.45, w_span / max(1, len(words)))
        for wi, word in enumerate(words):
            wst = w_start + wi * per_word
            wed = min(ed - 0.5, wst + per_word * 0.85)
            word_items.append(
                {
                    "start": round(wst, 4),
                    "end": round(wed, 4),
                    "text": word,
                }
            )

    full_selfread_raw = json.dumps({"sessions": selfread_sessions}, indent=2)
    # Also construct a truncated response to exercise truncated-JSON salvage
    truncated_selfread_raw = full_selfread_raw[: len(full_selfread_raw) // 2]

    return {
        "video_id": "demo_video",
        "duration_sec": duration_sec,
        "word_items": word_items,
        "scenes": SYNTHETIC_SCENES,
        "selfread_raw": full_selfread_raw,
        "truncated_selfread_raw": truncated_selfread_raw,
        "prompt": DEMO_VIDEOMME_PROMPT,
        "expected_topic": "Absorbance Peak Measurement",
        "expected_answer": "B. 540 nm",
    }


def run_demo(
    out_dir: str | Path,
    *,
    seed: int = 42,
    use_gumbel: bool = False,
    high_frames: int = 4,
    mid_frames: int = 8,
    low_frames: int = 32,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Execute the full 3-stage MemoryCard pipeline on a synthetic video on CPU."""
    t_start = time.perf_counter()
    out_root = Path(out_dir)
    asr_root = out_root / "asr"
    cards_root = out_root / "cards"
    mem_root = out_root / "memory"
    raw_root = out_root / "selfread_raw"
    frames_root = out_root / "raw_keyframes"
    debug_root = out_root / "debug_retrieval_cards"
    for d in (asr_root, cards_root, mem_root, raw_root, frames_root, debug_root):
        d.mkdir(parents=True, exist_ok=True)

    ep = build_synthetic_episode(duration_sec=360.0)
    vid = ep["video_id"]
    duration_sec = float(ep["duration_sec"])

    # ---------------- Stage 1: Punctuation-based ASR merging ----------------
    segments = merge_timestamp_items_by_punc(
        ep["word_items"],
        max_gap_sec=0.5,
        max_seg_sec=6.0,
        max_tokens_per_seg=25,
    )
    full_text = " ".join(seg["text"] for seg in segments)
    asr_record = {
        "video_id": vid,
        "video_name": f"{vid}.mp4",
        "video_path": f"synthetic://{vid}.mp4",
        "duration_sec": duration_sec,
        "duration_label": infer_duration_label(duration_sec, "medium"),
        "audio_ok": True,
        "full_text": full_text,
        "segments": segments,
        "chunks": [],
    }
    asr_json_path = asr_root / f"{vid}.json"
    asr_json_path.write_text(json.dumps(asr_record, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- Stage 2: Self-read parse, sanitize, align & render ----
    salvaged_count = len(parse_selfread_output(ep["truncated_selfread_raw"], duration_sec))
    parsed_sessions = parse_selfread_output(ep["selfread_raw"], duration_sec)
    cfg = MEMORY_CONFIG["medium"]
    sessions = sanitize_sessions(
        parsed_sessions,
        duration_sec=duration_sec,
        session_min=cfg["session_min"],
        session_max=cfg["session_max"],
        total_kf_budget=cfg["total_kf_budget"],
    )

    # Persist raw self-read text (verifying P1 fix contract)
    selfread_raw_path = raw_root / f"{vid}.txt"
    selfread_raw_path.write_text(ep["selfread_raw"], encoding="utf-8")

    # Build lookup by topic for synthetic frame rendering
    scene_by_topic = {sc["topic"]: (idx, sc) for idx, sc in enumerate(ep["scenes"])}

    vid_cards_dir = cards_root / vid
    vid_cards_dir.mkdir(parents=True, exist_ok=True)

    memory_slots: List[Dict[str, Any]] = []
    card_metadata: List[Dict[str, Any]] = []
    assigned_seg_spans: List[Tuple[float, float, str]] = []

    for i, sess in enumerate(sessions):
        slot_id = f"slot_{i:04d}"
        st, ed = float(sess["start"]), float(sess["end"])
        seg_in_slot, heard_in_slot = slice_asr_segments_by_window(segments, st, ed)
        for sg in seg_in_slot:
            assigned_seg_spans.append((sg["start"], sg["end"], sg["text"]))

        topic = sess["topic"]
        summary = sess["summary"]
        sc_idx, sc_info = scene_by_topic.get(topic, (i % len(ep["scenes"]), ep["scenes"][i % len(ep["scenes"])]))
        kf_ts = list(sess["keyframes"])

        kf_records: List[Dict[str, Any]] = []
        for k, ts in enumerate(kf_ts):
            raw_jpg = frames_root / f"{slot_id}_kf_{k:02d}.raw.jpg"
            frame_img = _draw_synthetic_frame(
                sc_info,
                scene_idx=sc_idx,
                kf_idx=k,
                total_kfs=len(kf_ts),
                ts_sec=float(ts),
                duration_sec=duration_sec,
            )
            frame_img.save(str(raw_jpg), format="JPEG", quality=90)

            card_path = str(vid_cards_dir / f"{slot_id}_kf_{k:02d}.jpg")
            ok, err = render_keyframe_card(
                out_path=card_path,
                slot_id=slot_id,
                slot_index=i,
                total_slots=len(sessions),
                kf_index=k,
                total_kfs_in_slot=len(kf_ts),
                start_sec=st,
                end_sec=ed,
                keyframe_jpg=str(raw_jpg),
                keyframe_ts=float(ts),
                topic=topic,
                heard=heard_in_slot,
            )
            if not ok:
                raise RuntimeError(f"Card rendering failed for {slot_id}: {err}")

            kf_records.append({"k": k, "ts": round(float(ts), 3), "card_path": card_path})
            card_metadata.append(
                {
                    "slot_id": slot_id,
                    "slot_index": i,
                    "k": k,
                    "ts": round(float(ts), 3),
                    "topic": topic,
                    "summary": summary,
                    "heard": heard_in_slot,
                    "tags": sc_info.get("tags", []),
                    "card_path": card_path,
                }
            )

        memory_slots.append(
            {
                "slot_id": slot_id,
                "start": round(st, 4),
                "end": round(ed, 4),
                "duration_sec": round(ed - st, 4),
                "topic": topic,
                "summary": summary,
                "session_asr_raw": heard_in_slot,
                "session_asr_segments_raw": seg_in_slot,
                "keyframes": kf_records,
            }
        )

    # Assert strict disjointness of midpoint ASR slicing (zero cross-session bleed)
    bleed_count = len(assigned_seg_spans) - len(set(assigned_seg_spans))
    assert bleed_count == 0, f"Detected {bleed_count} duplicated ASR segments across sessions!"

    pool_card_paths = list_pool_cards(str(cards_root), vid, max_n=cfg["total_kf_budget"])
    memory_record = {
        "video_id": vid,
        "video_name": f"{vid}.mp4",
        "video_path": f"synthetic://{vid}.mp4",
        "duration_sec": duration_sec,
        "duration_label": "medium",
        "config_used": {
            "total_kf_budget": cfg["total_kf_budget"],
            "session_min": cfg["session_min"],
            "session_max": cfg["session_max"],
            "header_h": HEADER_H,
        },
        "asr_prompt_preview_chars": len(asr_text_with_timestamps(segments)),
        "memory_pool_size": len(pool_card_paths),
        "pool_card_paths": pool_card_paths,
        "memory_slots": memory_slots,
    }
    memory_json_path = mem_root / f"{vid}.json"
    memory_json_path.write_text(json.dumps(memory_record, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- Stage 3: Retrieval, 4H+8M+32L & Temporal Reorder ------
    pool_arr = load_cards_as_ndarray(pool_card_paths)
    question = extract_question(ep["prompt"], task="videomme")
    scores = mock_score_cards(question, card_metadata, pool_images=pool_arr)
    indices = select_cards_with_gumbel(scores, tau=0.8, use_gumbel=use_gumbel, seed=seed)

    alloc = allocate_multires_cards(
        pool_arr,
        indices,
        high_frames=high_frames,
        mid_frames=mid_frames,
        low_frames=low_frames,
        temporal_order=True,
    )
    assert alloc.selected_indices == sorted(alloc.selected_indices), "Temporal order invariant violated!"

    contact_sheet_png = dump_retrieval_overview(
        visual_tmp=alloc.visual_tmp,
        indices=indices,
        high_n=high_frames,
        mid_n=mid_frames,
        low_n=low_frames,
        out_dir=str(out_root),
        video_id_hint=vid,
        question_hint=question,
        filename="retrieval_contact_sheet.png",
    )
    debug_overview_jpg = dump_retrieval_overview(
        visual_tmp=alloc.visual_tmp,
        indices=indices,
        high_n=high_frames,
        mid_n=mid_frames,
        low_n=low_frames,
        out_dir=str(debug_root),
        video_id_hint=vid,
        question_hint=question,
        filename=f"retrieval_{vid}.jpg",
    )

    elapsed_sec = round(time.perf_counter() - t_start, 3)
    top_high_cards = [
        {
            "pool_index": int(idx),
            "slot_id": card_metadata[int(idx)]["slot_id"],
            "ts": card_metadata[int(idx)]["ts"],
            "topic": card_metadata[int(idx)]["topic"],
            "score": round(float(scores[int(idx)]), 3),
        }
        for idx in indices[:high_frames]
    ]

    summary = {
        "video_id": vid,
        "elapsed_sec": elapsed_sec,
        "stage1_asr_segments": len(segments),
        "stage2_salvaged_truncated_sessions": salvaged_count,
        "stage2_sessions": len(sessions),
        "stage2_cards_rendered": len(pool_card_paths),
        "stage2_asr_cross_session_bleed": bleed_count,
        "card_dimensions": [int(pool_arr.shape[2]), int(pool_arr.shape[1])],
        "stage3_question": question,
        "stage3_expected_topic": ep["expected_topic"],
        "stage3_expected_answer": ep["expected_answer"],
        "stage3_selected_count": len(alloc.images),
        "stage3_temporal_order_verified": alloc.selected_indices == sorted(alloc.selected_indices),
        "stage3_top_high_cards": top_high_cards,
        "stage3_budget": alloc.budget,
        "artifacts": {
            "out_root": str(out_root),
            "asr_json": str(asr_json_path),
            "memory_json": str(memory_json_path),
            "selfread_raw": str(selfread_raw_path),
            "cards_dir": str(vid_cards_dir),
            "contact_sheet_png": str(contact_sheet_png),
            "debug_overview_jpg": str(debug_overview_jpg),
        },
    }

    if not quiet:
        b = alloc.budget
        print("=" * 72)
        print("MemoryCard Zero-GPU End-to-End Demo (EMNLP 2026 Main)")
        print("=" * 72)
        print(f"Stage 1 (ASR Merge)      : {len(ep['word_items'])} words -> {len(segments)} timestamped segments")
        print(
            f"Stage 2 (Memory Cards)   : {len(sessions)} sessions | {len(pool_card_paths)} cards "
            f"({pool_arr.shape[2]}x{pool_arr.shape[1]} incl. {HEADER_H}px header)"
        )
        print(
            f"  - Midpoint ASR bleed   : {bleed_count} duplicated segments (strict disjoint partition)"
        )
        print(
            f"  - Truncated JSON test  : salvaged {salvaged_count} complete sessions from half-cut output"
        )
        print(f"Stage 3 (Retrieval)      : Q = \"{question}\"")
        print(
            f"  - Allocation (Eq. 13)  : {b['high_frames']}H + {b['mid_frames']}M + {b['low_frames']}L = "
            f"{b['total_cards']} cards ({b['high_res_equivalents']} high-res equiv.)"
        )
        print(
            f"  - Token Budget         : {b['estimated_visual_tokens']} vs {b['baseline_visual_tokens']} tokens "
            f"({b['token_overhead_pct']:+.2f}% tokens for {b['coverage_multiplier']}x event cards)"
        )
        print(
            f"  - Temporal Order       : verified monotonic ({alloc.selected_indices[:6]} ... {alloc.selected_indices[-3:]})"
        )
        print("  - Top-4 HIGH-res hits  :")
        for rank, c in enumerate(top_high_cards, 1):
            print(
                f"      #{rank} pool[{c['pool_index']:3d}] ({c['slot_id']} @ {fmt_hms_short(c['ts'])}) "
                f"score={c['score']:.2f} | {c['topic']}"
            )
        print(f"Completed in {elapsed_sec:.2f}s (0 GPU, 0 API keys, 0 ffmpeg)")
        print(f"Contact sheet saved to   : {contact_sheet_png}")
        print("=" * 72)

    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="memorycard-demo",
        description="Run the <2s zero-GPU MemoryCard synthetic video pipeline demo.",
    )
    parser.add_argument(
        "--out",
        "--out-dir",
        dest="out_dir",
        default="outputs/memorycard_demo",
        help="Output directory for generated ASR JSON, Memory Cards, and contact sheet.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        default=True,
        help="Run with deterministic zero-GPU mock retrieval (default).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for optional Gumbel sampling.")
    parser.add_argument(
        "--use-gumbel",
        action="store_true",
        help="Enable Gumbel-Max perturbation during card ranking (matching TextImageMatching).",
    )
    parser.add_argument("--high-frames", type=int, default=4, help="Number of High-res (W/2) cards.")
    parser.add_argument("--mid-frames", type=int, default=8, help="Number of Mid-res (W/4) cards.")
    parser.add_argument("--low-frames", type=int, default=32, help="Number of Low-res (W/8) cards.")
    parser.add_argument("--quiet", action="store_true", help="Suppress stdout summary.")
    args = parser.parse_args(argv)

    run_demo(
        out_dir=args.out_dir,
        seed=args.seed,
        use_gumbel=args.use_gumbel,
        high_frames=args.high_frames,
        mid_frames=args.mid_frames,
        low_frames=args.low_frames,
        quiet=args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
