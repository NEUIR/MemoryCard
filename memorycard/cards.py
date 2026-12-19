"""PIL-based Memory Card rendering, loading, and retrieval contact-sheet export."""

from __future__ import annotations

import os
import time as _time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from memorycard.pipeline import (
    HEADER_H,
    HEARD_MAX_CHARS,
    TOPIC_MAX_CHARS,
    fmt_hms_short,
    normalize_text,
)

_FONT_CACHE: Dict[Tuple[int, bool], ImageFont.ImageFont] = {}

_BOLD_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/arialbd.ttf",
    "DejaVuSans-Bold.ttf",
)

_REGULAR_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/arial.ttf",
    "DejaVuSans.ttf",
)


def get_font(size: int, bold: bool = True) -> ImageFont.ImageFont:
    """Load a scalable cross-platform TrueType font with graceful Pillow fallback."""
    key = (int(size), bool(bold))
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]

    candidates = (
        _BOLD_FONT_CANDIDATES + _REGULAR_FONT_CANDIDATES
        if bold
        else _REGULAR_FONT_CANDIDATES + _BOLD_FONT_CANDIDATES
    )
    for path in candidates:
        if os.path.isabs(path) and not os.path.exists(path):
            continue
        try:
            font = ImageFont.truetype(path, size)
            _FONT_CACHE[key] = font
            return font
        except Exception:
            continue

    try:
        font = ImageFont.load_default(size=size)
    except TypeError:
        font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _wrap_text_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> List[str]:
    """Greedy word-wrap so each line fits within ``max_width`` pixels."""
    words = (text or "").split()
    if not words:
        return [""]
    lines: List[str] = []
    cur = words[0]
    for w in words[1:]:
        candidate = cur + " " + w
        try:
            bbox = draw.textbbox((0, 0), candidate, font=font)
            tw = bbox[2] - bbox[0]
        except Exception:
            tw = font.getsize(candidate)[0] if hasattr(font, "getsize") else len(candidate) * 8
        if tw <= max_width:
            cur = candidate
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def render_card_from_image(
    keyframe: Image.Image,
    *,
    slot_index: int,
    total_slots: int,
    kf_index: int,
    total_kfs_in_slot: int,
    start_sec: float,
    end_sec: float,
    keyframe_ts: float,
    topic: str,
    heard: str,
    header_h: int = HEADER_H,
    show_temporal_span: bool = True,
    show_topic: bool = True,
    show_heard: bool = True,
) -> Image.Image:
    """Render one Memory Card in memory: ``header_h`` dark header + native RGB frame."""
    kf = keyframe.convert("RGB")
    kw, kh = kf.size

    canvas_w = kw
    canvas_h = int(header_h) + kh
    canvas = Image.new("RGB", (canvas_w, canvas_h), (28, 32, 40))
    draw = ImageDraw.Draw(canvas)

    pad_x = 12
    cur_y = 6

    meta_font = get_font(16, bold=True)
    topic_font = get_font(20, bold=True)
    heard_font = get_font(22, bold=False)

    if show_temporal_span:
        meta_text = (
            f"Slot {slot_index + 1}/{total_slots}   "
            f"KF {kf_index + 1}/{total_kfs_in_slot}   |   "
            f"{fmt_hms_short(start_sec)} - {fmt_hms_short(end_sec)}   "
            f"@ {fmt_hms_short(keyframe_ts)}"
        )
    else:
        meta_text = (
            f"Slot {slot_index + 1}/{total_slots}   "
            f"KF {kf_index + 1}/{total_kfs_in_slot}"
        )
    draw.text((pad_x, cur_y), meta_text, fill=(180, 200, 230), font=meta_font)
    cur_y += 22

    if show_topic:
        topic_text = (topic or "").strip()
        if len(topic_text) > TOPIC_MAX_CHARS:
            topic_text = topic_text[:TOPIC_MAX_CHARS].rstrip() + "..."
        if topic_text:
            draw.text((pad_x, cur_y), "Topic: " + topic_text, fill=(255, 255, 255), font=topic_font)
            cur_y += 24

    if show_heard:
        heard_text = normalize_text(heard or "")
        if len(heard_text) > HEARD_MAX_CHARS:
            heard_text = heard_text[:HEARD_MAX_CHARS].rstrip() + "..."
        if heard_text:
            wrapped = _wrap_text_to_width(
                draw, "Heard: " + heard_text, heard_font, max(40, canvas_w - 2 * pad_x)
            )
            line_h = 26
            for ln in wrapped:
                if cur_y + line_h > int(header_h) - 4:
                    break
                draw.text((pad_x, cur_y), ln, fill=(255, 255, 255), font=heard_font)
                cur_y += line_h

    canvas.paste(kf, (0, int(header_h)))
    return canvas


def render_keyframe_card(
    *,
    out_path: str,
    slot_id: str,
    slot_index: int,
    total_slots: int,
    kf_index: int,
    total_kfs_in_slot: int,
    start_sec: float,
    end_sec: float,
    keyframe_jpg: str,
    keyframe_ts: float,
    topic: str,
    heard: str,
    header_h: int = HEADER_H,
) -> Tuple[bool, str]:
    """Load ``keyframe_jpg``, prepend the ``120 px`` Memory Card header, and save JPEG."""
    del slot_id  # preserved in signature for full backwards compatibility
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    try:
        kf = Image.open(keyframe_jpg).convert("RGB")
    except Exception as e:
        return False, f"open_fail:{keyframe_jpg}:{e!r}"

    canvas = render_card_from_image(
        kf,
        slot_index=slot_index,
        total_slots=total_slots,
        kf_index=kf_index,
        total_kfs_in_slot=total_kfs_in_slot,
        start_sec=start_sec,
        end_sec=end_sec,
        keyframe_ts=keyframe_ts,
        topic=topic,
        heard=heard,
        header_h=header_h,
    )
    try:
        canvas.save(out_path, format="JPEG", quality=92)
    except Exception as e:
        return False, repr(e)
    return True, ""


def list_pool_cards(cards_root: str, vid: str, max_n: int = 128) -> List[str]:
    """List up to ``max_n`` rendered Memory Card JPEGs for ``vid`` in chronological order."""
    d = Path(cards_root) / str(vid)
    if not d.is_dir():
        return []
    paths = sorted(p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    return [str(p) for p in paths][:max_n]


def load_cards_as_ndarray(card_paths: List[str]) -> np.ndarray:
    """Load a list of Memory Card image files into an ``(N, H, W, 3)`` ``uint8`` array."""
    if not card_paths:
        return np.zeros((1, 336, 336, 3), dtype=np.uint8)
    first = Image.open(card_paths[0]).convert("RGB")
    cw, ch = first.size
    arrs = []
    for p in card_paths:
        im = Image.open(p).convert("RGB")
        if im.size != (cw, ch):
            im = im.resize((cw, ch), Image.Resampling.LANCZOS)
        arrs.append(np.array(im))
    return np.stack(arrs, axis=0)


def dump_retrieval_overview(
    visual_tmp: List[Optional[Image.Image]],
    indices: np.ndarray,
    high_n: int,
    mid_n: int,
    low_n: int,
    out_dir: str,
    video_id_hint: str = "",
    question_hint: str = "",
    filename: Optional[str] = None,
) -> Optional[str]:
    """Render a 3-band HIGH / MID / LOW contact sheet of retrieved Memory Cards."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    high_imgs: List[Tuple[int, Image.Image]] = []
    mid_imgs: List[Tuple[int, Image.Image]] = []
    low_imgs: List[Tuple[int, Image.Image]] = []
    for rank, idx in enumerate(indices[: high_n + mid_n + low_n]):
        idx_int = int(idx)
        im = visual_tmp[idx_int] if idx_int < len(visual_tmp) else None
        if im is None:
            continue
        if rank < high_n:
            high_imgs.append((idx_int, im))
        elif rank < high_n + mid_n:
            mid_imgs.append((idx_int, im))
        else:
            low_imgs.append((idx_int, im))

    display_w_high, display_w_mid, display_w_low = 320, 220, 130
    band_pad, row_pad, band_label_h = 16, 6, 28

    def _resize_to_w(im: Image.Image, target_w: int) -> Image.Image:
        w, h = im.size
        if w == 0:
            return im
        target_h = max(1, int(round(h * (target_w / w))))
        return im.resize((target_w, target_h), Image.Resampling.LANCZOS)

    high_disp = [(i, _resize_to_w(im, display_w_high)) for i, im in high_imgs]
    mid_disp = [(i, _resize_to_w(im, display_w_mid)) for i, im in mid_imgs]
    low_disp = [(i, _resize_to_w(im, display_w_low)) for i, im in low_imgs]

    def _row_dims(disp_list: List[Tuple[int, Image.Image]], max_per_row: int) -> Tuple[int, int, int]:
        if not disp_list:
            return 0, 0, 0
        tile_h = max(im.size[1] for _, im in disp_list)
        tile_w = max(im.size[0] for _, im in disp_list)
        n = len(disp_list)
        cols = min(n, max_per_row)
        rows = (n + cols - 1) // cols
        band_w = cols * tile_w + (cols + 1) * row_pad
        band_h = rows * tile_h + (rows + 1) * row_pad + band_label_h
        return band_w, band_h, tile_h

    high_w, high_h, _ = _row_dims(high_disp, max_per_row=8)
    mid_w, mid_h, _ = _row_dims(mid_disp, max_per_row=8)
    low_w, low_h, _ = _row_dims(low_disp, max_per_row=8)

    canvas_w = max(high_w, mid_w, low_w) + 2 * band_pad
    canvas_h = (high_h + mid_h + low_h) + 4 * band_pad + 60
    canvas_w = max(canvas_w, 600)
    canvas_h = max(canvas_h, 200)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 245, 247))

    draw = ImageDraw.Draw(canvas)
    title_font = get_font(18, bold=True)
    label_font = get_font(14, bold=True)
    tag_font = get_font(11, bold=False)

    title = f"vid={video_id_hint}  picked={len(high_imgs)}H+{len(mid_imgs)}M+{len(low_imgs)}L"
    if question_hint:
        qh = question_hint.strip().replace("\n", " ")
        if len(qh) > 90:
            qh = qh[:90] + "..."
        title = title + "   |   Q: " + qh
    draw.rectangle([0, 0, canvas_w, 50], fill=(28, 32, 40))
    draw.text((10, 14), title, fill=(255, 255, 255), font=title_font)

    cur_y = 60

    def _paint_band(
        disp_list: List[Tuple[int, Image.Image]],
        tier_name: str,
        max_per_row: int,
    ) -> None:
        nonlocal cur_y
        if not disp_list:
            return
        tile_h = max(im.size[1] for _, im in disp_list)
        tile_w = max(im.size[0] for _, im in disp_list)
        cols = min(len(disp_list), max_per_row)
        rows = (len(disp_list) + max_per_row - 1) // max_per_row
        band_w = cols * tile_w + (cols + 1) * row_pad
        band_h = rows * tile_h + (rows + 1) * row_pad + band_label_h

        band_x0 = max(band_pad, (canvas_w - band_w) // 2)
        draw.rectangle([band_x0, cur_y, band_x0 + band_w, cur_y + band_label_h], fill=(60, 70, 90))
        draw.text(
            (band_x0 + 8, cur_y + 6),
            f"{tier_name}  ({len(disp_list)} cards)",
            fill=(255, 255, 255),
            font=label_font,
        )
        inner_y = cur_y + band_label_h + row_pad
        for i, (orig_idx, im) in enumerate(disp_list):
            col = i % max_per_row
            row = i // max_per_row
            x = band_x0 + row_pad + col * (tile_w + row_pad)
            y = inner_y + row * (tile_h + row_pad)
            paste_x = x + (tile_w - im.size[0]) // 2
            paste_y = y + (tile_h - im.size[1]) // 2
            canvas.paste(im, (paste_x, paste_y))
            tag = f"#{i + 1} pool[{orig_idx}]"
            draw.rectangle([x, y, x + 88, y + 16], fill=(0, 0, 0))
            draw.text((x + 3, y + 1), tag, fill=(255, 255, 255), font=tag_font)
        cur_y += band_h + band_pad

    _paint_band(high_disp, "HIGH (W/2 x H/2)", max_per_row=8)
    _paint_band(mid_disp, "MID  (W/4 x H/4)", max_per_row=8)
    _paint_band(low_disp, "LOW  (W/8 x H/8)", max_per_row=8)

    if filename:
        out_path = Path(out_dir) / filename
    else:
        ts = _time.strftime("%Y%m%d_%H%M%S")
        safe_vid = "".join(
            c if c.isalnum() or c in "._-" else "_" for c in (video_id_hint or "novid")
        )[:64]
        out_path = Path(out_dir) / f"retrieval_{ts}_{safe_vid}.jpg"

    fmt = "PNG" if out_path.suffix.lower() == ".png" else "JPEG"
    save_kwargs = {"format": fmt}
    if fmt == "JPEG":
        save_kwargs["quality"] = 88
    canvas.save(str(out_path), **save_kwargs)
    return str(out_path)
