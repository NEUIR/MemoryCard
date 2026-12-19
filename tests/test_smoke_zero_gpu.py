"""Zero-GPU smoke & regression test suite for NEUIR/MemoryCard (EMNLP 2026 Main)."""

from __future__ import annotations

import importlib.util
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

import memorycard
from memorycard.cards import dump_retrieval_overview, render_keyframe_card
from memorycard.demo import run_demo
from memorycard.longclip_loader import (
    load_longclip_lazy,
    reset_longclip_cache,
    resolve_longclip_ckpt,
    resolve_longclip_paths,
)
from memorycard.pipeline import (
    HEADER_H,
    infer_duration_label,
    iter_time_windows,
    merge_timestamp_items_by_punc,
    parse_selfread_output,
    salvage_truncated_sessions,
    sanitize_sessions,
    slice_asr_segments_by_window,
)
from memorycard.retrieval import (
    RESOLUTION_CONFIGS,
    allocate_multires_cards,
    compute_visual_token_budget,
    extract_question,
    strip_card_header,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script_module(rel_path: str, module_name: str):
    """Import a standalone script module by path on CPU without GPU libraries."""
    full_path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, full_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Stage 1: ASR time windows & punctuation merging
# ---------------------------------------------------------------------------
def test_stage1_asr_merging_and_windows_cpu():
    extract_asr = _load_script_module("scripts/build_memory/extract_asr.py", "mc_extract_asr")

    windows = iter_time_windows(duration_sec=75.0, chunk_sec=30.0, overlap_sec=0.0)
    assert windows == [(0.0, 30.0), (30.0, 60.0), (60.0, 75.0)]
    assert extract_asr.iter_time_windows(75.0, 30.0, 0.0) == windows

    # English punctuation + pause gap split
    en_words = [
        {"start": 0.0, "end": 0.3, "text": "Hello"},
        {"start": 0.35, "end": 0.7, "text": "world."},
        {"start": 0.8, "end": 1.1, "text": "Next"},
        {"start": 2.0, "end": 2.4, "text": "clause"},
    ]
    en_merged = merge_timestamp_items_by_punc(en_words, max_gap_sec=0.5)
    assert [s["text"] for s in en_merged] == ["Hello world.", "Next", "clause"]
    assert extract_asr.merge_timestamp_items_by_punc(en_words, max_gap_sec=0.5) == en_merged

    # CJK tokens join without inserted spaces
    zh_words = [
        {"start": 0.0, "end": 0.2, "text": "你好"},
        {"start": 0.25, "end": 0.5, "text": "世界。"},
    ]
    zh_merged = merge_timestamp_items_by_punc(zh_words)
    assert len(zh_merged) == 1
    assert zh_merged[0]["text"] == "你好世界。"

    assert infer_duration_label(60.0) == "short"
    assert infer_duration_label(180.0) == "medium"
    assert infer_duration_label(600.0) == "long"
    assert infer_duration_label(600.0, fallback="short") == "short"


# ---------------------------------------------------------------------------
# 2. Stage 2: Self-read parsing, salvage, loop-safe sanitization & midpoint ASR
# ---------------------------------------------------------------------------
def test_stage2_selfread_parse_and_truncated_salvage():
    build_memory = _load_script_module("scripts/build_memory/build_memory.py", "mc_build_memory")

    fenced = """```json
    {"sessions": [
      {"start": 0.0, "end": 30.0, "topic": "Intro", "summary": "Title slide.", "keyframes": [5.0, 20.0]},
      {"start": 30.0, "end": 60.0, "topic": "Demo", "summary": "Lab bench.", "keyframes": [40.0, 55.0]}
    ]}
    ```"""
    parsed = parse_selfread_output(fenced, duration_sec=60.0)
    assert len(parsed) == 2
    assert parsed[0]["topic"] == "Intro"
    assert len(build_memory.parse_selfread_output(fenced, duration_sec=60.0)) == 2

    # Truncated JSON mid-object must salvage all preceding complete session dicts
    truncated = (
        '{"sessions": ['
        '{"start": 0.0, "end": 20.0, "topic": "A", "summary": "S1", "keyframes": [10.0]},'
        '{"start": 20.0, "end": 40.0, "topic": "B", "summary": "S2", "keyframes": [30.0]},'
        '{"start": 40.0, "end": 60.0, "topic": "Trun'
    )
    salvaged = salvage_truncated_sessions(truncated)
    assert len(salvaged) == 2
    assert [s["topic"] for s in parse_selfread_output(truncated, duration_sec=60.0)] == ["A", "B"]


def test_stage2_sanitize_sessions_invariants_and_short_clip_termination():
    build_memory = _load_script_module("scripts/build_memory/build_memory.py", "mc_build_memory")

    # Standard 300s video -> exact 128 keyframes, 16..32 sessions, contiguous & ordered
    raw_sessions = [
        {"start": i * 30.0, "end": (i + 1) * 30.0, "topic": f"T{i}", "summary": "S", "keyframes": [i * 30.0 + 15.0]}
        for i in range(10)
    ]
    for fn in (sanitize_sessions, build_memory.sanitize_sessions):
        out = fn(raw_sessions, duration_sec=300.0, session_min=16, session_max=32, total_kf_budget=128)
        assert 16 <= len(out) <= 32
        assert sum(len(s["keyframes"]) for s in out) == 128
        for i, s in enumerate(out):
            assert s["end"] > s["start"]
            assert s["keyframes"] == sorted(s["keyframes"])
            assert all(s["start"] < t < s["end"] for t in s["keyframes"])
            if i > 0:
                assert s["start"] >= out[i - 1]["end"] - 1e-6

    # Ultra-short clip regression guard: MUST NOT hang in an infinite rounding loop
    short_raw = [{"start": 0.0, "end": 0.8, "topic": "Quick", "summary": "Fast", "keyframes": [0.4]}]
    for fn in (sanitize_sessions, build_memory.sanitize_sessions):
        out_short = fn(short_raw, duration_sec=0.8, session_min=16, session_max=32, total_kf_budget=128)
        assert 16 <= len(out_short) <= 32
        assert sum(len(s["keyframes"]) for s in out_short) == 128


def test_stage2_midpoint_asr_zero_cross_session_bleed():
    # Segment straddling boundary t=10.0: midpoint is 9.9 -> belongs ONLY to [0, 10)
    # Segment straddling boundary t=10.0: midpoint is 10.0 -> belongs ONLY to [10, 20)
    segments = [
        {"start": 2.0, "end": 4.0, "mid": 3.0, "text": "opening line"},
        {"start": 7.8, "end": 12.0, "mid": 9.9, "text": "straddle left"},
        {"start": 8.0, "end": 12.0, "mid": 10.0, "text": "straddle exact boundary"},
        {"start": 14.0, "end": 18.0, "mid": 16.0, "text": "second session line"},
    ]
    w1_segs, w1_txt = slice_asr_segments_by_window(segments, 0.0, 10.0)
    w2_segs, w2_txt = slice_asr_segments_by_window(segments, 10.0, 20.0)

    texts_1 = {s["text"] for s in w1_segs}
    texts_2 = {s["text"] for s in w2_segs}
    assert texts_1 == {"opening line", "straddle left"}
    assert texts_2 == {"straddle exact boundary", "second session line"}
    assert texts_1.isdisjoint(texts_2)
    assert "straddle exact boundary" not in w1_txt
    assert "straddle left" not in w2_txt


def test_stage2_pil_card_rendering_and_selfread_raw_persistence(tmp_path: Path, monkeypatch):
    build_memory = _load_script_module("scripts/build_memory/build_memory.py", "mc_build_memory")

    raw_frame = tmp_path / "frame.jpg"
    Image.new("RGB", (320, 180), color=(40, 80, 120)).save(raw_frame, format="JPEG")

    card_a = tmp_path / "card_pkg.jpg"
    ok, err = render_keyframe_card(
        out_path=str(card_a),
        slot_id="slot_0000",
        slot_index=0,
        total_slots=16,
        kf_index=0,
        total_kfs_in_slot=4,
        start_sec=0.0,
        end_sec=20.0,
        keyframe_jpg=str(raw_frame),
        keyframe_ts=5.0,
        topic="Test Topic",
        heard="Test spoken utterance inside session zero.",
    )
    assert ok and err == ""
    with Image.open(card_a) as im:
        assert im.size == (320, 180 + HEADER_H)

    # Also verify standalone build_memory.build_memory_for_video writes selfread_raw/{vid}.txt
    fake_raw_text = '{"sessions": [{"start": 0.0, "end": 10.0, "topic": "T", "summary": "S", "keyframes": [5.0]}]}'

    def _fake_run_selfread(**kwargs):
        return (
            [{"start": 0.0, "end": 10.0, "topic": "T", "summary": "S", "keyframes": [5.0]}],
            fake_raw_text,
        )

    def _fake_ffmpeg_dump(video_path, ts_sec, out_jpg, timeout=30, q=2):
        Path(out_jpg).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(raw_frame, out_jpg)
        return True, ""

    monkeypatch.setattr(build_memory, "run_selfread", _fake_run_selfread)
    monkeypatch.setattr(build_memory, "ffmpeg_dump_frame", _fake_ffmpeg_dump)

    out_root = tmp_path / "mem_out"
    rec, _timing = build_memory.build_memory_for_video(
        model=None,
        processor=None,
        item={"vid": "vid001", "video_path": str(raw_frame), "duration_label": "short"},
        asr_obj={"duration_sec": 10.0, "duration_label": "short", "segments": []},
        out_root=out_root,
        selfread_max_new_tokens=256,
        frame_timeout_sec=5,
        keep_intermediate_frames=False,
    )
    raw_file = out_root / "selfread_raw" / "vid001.txt"
    assert raw_file.is_file()
    assert raw_file.read_text(encoding="utf-8") == fake_raw_text
    assert rec["memory_pool_size"] == 1


# ---------------------------------------------------------------------------
# 3. Stage 3: Question extraction, 4H+8M+32L budget, temporal order & contact sheet
# ---------------------------------------------------------------------------
def test_stage3_retrieval_budget_and_temporal_reordering(tmp_path: Path):
    # Question extraction across all supported benchmark formats
    vmme_prompt = (
        "Select the best answer to the following multiple-choice question based on the "
        "video and the subtitles. Respond with only the letter (A, B, C, or D) of the "
        "correct option.\nWhat color is the flask?\nA. Red\nB. Pink\nC. Blue\nD. Green"
    )
    assert extract_question(vmme_prompt, "videomme") == "What color is the flask?"
    assert extract_question("What happens first?\nA. X\nB. Y", "longvideobench_val_v") == "What happens first?"
    assert (
        extract_question("\nQuestion: Who enters the room?\nOnly give the best option.\nBest option: (", "mlvu")
        == "Who enters the room?"
    )

    # Eq. (13) visual token budget check for R1..R6
    b_r4 = compute_visual_token_budget(4, 8, 32)
    assert b_r4["total_cards"] == 44
    assert b_r4["high_res_equivalents"] == 8.0
    assert b_r4["coverage_multiplier"] == 5.5
    assert b_r4["estimated_visual_tokens"] == 2852
    assert 3.0 <= b_r4["token_overhead_pct"] <= 3.5

    for name, cfg in RESOLUTION_CONFIGS.items():
        b = compute_visual_token_budget(cfg["high"], cfg["mid"], cfg["low"])
        assert b["high_res_equivalents"] == 8.0, f"{name} should equal 8.0 high-res frame equivalents"

    # 3-tier resolution allocation + chronological reordering
    pool = np.zeros((64, 480, 640, 3), dtype=np.uint8)
    for i in range(64):
        pool[i, :, :, 0] = (i * 4) % 256

    # Intentionally unsorted relevance ranking with 64 unique pool indices
    top12 = [50, 12, 3, 41, 60, 2, 18, 25, 33, 7, 45, 55]
    rest = [i for i in range(64) if i not in set(top12)]
    indices = np.array(top12 + rest)
    alloc_temporal = allocate_multires_cards(pool, indices, high_frames=4, mid_frames=8, low_frames=32, temporal_order=True)
    assert len(alloc_temporal.images) == 44
    assert alloc_temporal.selected_indices == sorted(alloc_temporal.selected_indices)

    # Check exact resized dimensions for each tier
    for idx in alloc_temporal.selected_indices:
        tier = alloc_temporal.tier_by_index[idx]
        im = alloc_temporal.visual_tmp[idx]
        assert im is not None
        if tier == "HIGH":
            assert im.size == (320, 240)
        elif tier == "MID":
            assert im.size == (160, 120)
        else:
            assert im.size == (80, 60)

    # Relevance ordering preserves rank order (non-monotonic)
    alloc_rel = allocate_multires_cards(pool, indices, high_frames=4, mid_frames=8, low_frames=32, temporal_order=False)
    assert alloc_rel.selected_indices[:4] == [50, 12, 3, 41]

    # LongVideoBench header strip check
    stripped = strip_card_header(pool[0], header_h=120)
    assert stripped.shape == (360, 640, 3)

    # Tiny-image clamp guard (must never produce 0-pixel dimensions)
    tiny_pool = np.zeros((4, 6, 6, 3), dtype=np.uint8)
    tiny_alloc = allocate_multires_cards(tiny_pool, [0, 1, 2, 3], high_frames=1, mid_frames=1, low_frames=2)
    assert all(im.size[0] >= 1 and im.size[1] >= 1 for im in tiny_alloc.images)

    # Contact-sheet export
    sheet_path = dump_retrieval_overview(
        visual_tmp=alloc_temporal.visual_tmp,
        indices=indices,
        high_n=4,
        mid_n=8,
        low_n=32,
        out_dir=str(tmp_path),
        video_id_hint="unit_test_vid",
        question_hint="Sample question?",
        filename="sheet.png",
    )
    assert sheet_path is not None and Path(sheet_path).is_file()
    with Image.open(sheet_path) as im:
        assert im.size[0] >= 600 and im.size[1] >= 200


# ---------------------------------------------------------------------------
# 4. LongCLIP lazy loader env-var precedence & mock loading
# ---------------------------------------------------------------------------
def test_longclip_lazy_loader_env_precedence_and_cache(tmp_path: Path):
    reset_longclip_cache()

    # Env var precedence: LONGCLIP_MODEL overrides LONGCLIP_CKPT
    repo, ckpt = resolve_longclip_paths(
        env={"LONGCLIP_REPO": "/r", "LONGCLIP_MODEL": "/m.pt", "LONGCLIP_CKPT": "/c.pt"}
    )
    assert repo == "/r" and ckpt == "/m.pt"

    # Fallback to LONGCLIP_CKPT when LONGCLIP_MODEL is unset
    repo2, ckpt2 = resolve_longclip_paths(env={"LONGCLIP_REPO": "/r", "LONGCLIP_CKPT": "/c.pt"})
    assert repo2 == "/r" and ckpt2 == "/c.pt"

    # Directory resolution finds longclip-L.pt
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    pt_file = ckpt_dir / "longclip-L.pt"
    pt_file.write_bytes(b"stub")
    assert resolve_longclip_ckpt(str(ckpt_dir)) == str(pt_file)

    with pytest.raises(FileNotFoundError):
        resolve_longclip_ckpt(str(tmp_path / "nonexistent.pt"))

    # Mock Long-CLIP repo to verify lazy load & caching
    mock_repo = tmp_path / "MockLongCLIP"
    (mock_repo / "model").mkdir(parents=True)
    (mock_repo / "model" / "__init__.py").write_text("", encoding="utf-8")
    (mock_repo / "model" / "longclip.py").write_text(
        "LOAD_CALLS = 0\n"
        "def load(path, device='cpu'):\n"
        "    global LOAD_CALLS\n"
        "    LOAD_CALLS += 1\n"
        "    return {'path': path, 'device': device}, lambda x: x\n",
        encoding="utf-8",
    )

    try:
        mod1, m1, _p1 = load_longclip_lazy(device="cpu", repo=str(mock_repo), ckpt=str(ckpt_dir))
        mod2, m2, _p2 = load_longclip_lazy(device="cpu", repo=str(mock_repo), ckpt=str(ckpt_dir))
        assert mod1 is mod2 and m1 is m2
        assert mod1.LOAD_CALLS == 1
        assert m1["path"] == str(pt_file)
    finally:
        reset_longclip_cache()
        sys.modules.pop("model.longclip", None)
        sys.modules.pop("model", None)
        if str(mock_repo) in sys.path:
            sys.path.remove(str(mock_repo))


# ---------------------------------------------------------------------------
# 5. Repository hygiene, P0/P1 regression guards & CITATION.cff validation
# ---------------------------------------------------------------------------
def test_repo_hygiene_p0_p1_regression_guards():
    # P0 #2: LongVideoBench utils.py exists and 'utils copy.py' is gone
    lvb_dir = REPO_ROOT / "lmms_eval" / "tasks" / "longvideobench"
    assert (lvb_dir / "utils.py").is_file()
    assert not (lvb_dir / "utils copy.py").exists()

    # P0 #3 & #4: Check all 9 card wrappers & repo-wide _word_size
    expected_wrappers = [
        "qwen3_vl_w_cards_videomme.py",
        "qwen3_vl_w_cards_mlvu.py",
        "qwen3_vl_w_cards_lvb.py",
        "qwen2_vl_w_cards_videomme.py",
        "qwen2_vl_w_cards_mlvu.py",
        "qwen2_vl_w_cards_lvb.py",
        "minicpm_v_w_cards_videomme.py",
        "minicpm_v_w_cards_mlvu.py",
        "minicpm_v_w_cards_lvb.py",
    ]
    models_dir = REPO_ROOT / "lmms_eval" / "models"
    for fname in expected_wrappers:
        p = models_dir / fname
        assert p.is_file(), f"Missing wrapper {fname}"
        txt = p.read_text(encoding="utf-8")
        assert "_word_size" not in txt
        assert not re.search(r"/(?:mnt\d+|Users|home)/[a-zA-Z0-9_.-]+/", txt)
        assert "load_longclip_lazy" in txt
        assert "torch.cuda.amp.autocast" not in txt
        assert not re.search(r"^clip_model,\s*clip_processor\s*=\s*longclip\.load", txt, flags=re.M)
        py_compile.compile(str(p), doraise=True)

    # Zero _word_size anywhere in lmms_eval/models/
    for py_file in models_dir.glob("*.py"):
        assert "_word_size" not in py_file.read_text(encoding="utf-8"), f"_word_size leak in {py_file.name}"

    # P0 #5: models/__init__.py guards hf_transfer and removes dead qwen2_vl_w_qframe
    models_init = (models_dir / "__init__.py").read_text(encoding="utf-8")
    assert "except ImportError:" in models_init
    assert '"qwen2_vl_w_qframe"' not in models_init
    for name in [w.replace(".py", "") for w in expected_wrappers]:
        assert f'"{name}"' in models_init

    # P0 #1 & #7: Launch scripts syntax check & path hygiene
    launch_scripts = sorted((REPO_ROOT / "scripts" / "launch").glob("*.sh"))
    assert len(launch_scripts) == 5
    for sh in launch_scripts:
        txt = sh.read_text(encoding="utf-8")
        assert "memorycard/build_memory" not in txt, f"Broken path in {sh.name}"
        proc = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
        assert proc.returncode == 0, f"bash -n failed on {sh.name}: {proc.stderr}"

    step3_txt = (REPO_ROOT / "scripts" / "launch" / "run_step3_eval_cards.sh").read_text(encoding="utf-8")
    assert 'DEBUG_DUMP_DIR="${DEBUG_DUMP_DIR-' in step3_txt
    assert 'MODEL_NAME="${MODEL_NAME:-' in step3_txt

    # P0 #6: Task YAMLs use env-overridable placeholders & expand cleanly
    for rel, var_name in [
        ("lmms_eval/tasks/videomme/videomme.yaml", "VIDEOMME_DIR"),
        ("lmms_eval/tasks/mlvu/mlvu.yaml", "MLVU_DIR"),
        ("lmms_eval/tasks/longvideobench/longvideobench_val_v.yaml", "LONGVIDEOBENCH_DIR"),
    ]:
        yml_txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert f"${{{var_name}:-" in yml_txt

    # Verify _expand_yaml_env_vars helper in lmms_eval/utils.py
    utils_src = (REPO_ROOT / "lmms_eval" / "utils.py").read_text(encoding="utf-8")
    assert "_expand_yaml_env_vars" in utils_src
    env_re = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")
    def _expand(v, env):
        return env_re.sub(lambda m: env.get(m.group(1)) or (m.group(2) or m.group(0)), v)
    assert _expand("${VIDEOMME_DIR:-/datasets/Video-MME}/data", {}) == "/datasets/Video-MME/data"
    assert _expand("${VIDEOMME_DIR:-/datasets/Video-MME}/data", {"VIDEOMME_DIR": "/custom/vmme"}) == "/custom/vmme/data"


def test_citation_cff_and_metadata_validity():
    cff_path = REPO_ROOT / "CITATION.cff"
    assert cff_path.is_file()
    data = yaml.safe_load(cff_path.read_text(encoding="utf-8"))
    assert data["cff-version"] == "1.2.0"
    assert data["license"] == "MIT"
    assert data["doi"] == "10.18653/2026.emnlp-main.553"
    assert data["url"] == "https://neuir.github.io/MemoryCard/"
    assert data["repository-code"] == "https://github.com/NEUIR/MemoryCard"
    assert len(data["authors"]) == 9
    assert [a["family-names"] for a in data["authors"]] == [
        "Yang",
        "Huang",
        "Li",
        "Liu",
        "Yan",
        "Gu",
        "Yu",
        "Li",
        "Sun",
    ]
    assert data["authors"][1]["orcid"] == "https://orcid.org/0009-0006-1236-5500"
    assert data["preferred-citation"]["start"] == 12687
    assert data["preferred-citation"]["end"] == 12709


# ---------------------------------------------------------------------------
# 6. End-to-end zero-GPU demo (Python API + subprocess CLI)
# ---------------------------------------------------------------------------
def test_end_to_end_demo_api_and_cli(tmp_path: Path):
    assert memorycard.__version__ == "1.0.0"

    # Python API run
    api_out = tmp_path / "api_demo"
    summary = run_demo(api_out, seed=42, quiet=True)
    assert summary["stage2_sessions"] == 16
    assert summary["stage2_cards_rendered"] == 128
    assert summary["stage2_asr_cross_session_bleed"] == 0
    assert summary["stage2_salvaged_truncated_sessions"] > 0
    assert summary["stage3_selected_count"] == 44
    assert summary["stage3_temporal_order_verified"] is True
    assert summary["stage3_top_high_cards"][0]["topic"] == "Absorbance Peak Measurement"
    assert Path(summary["artifacts"]["asr_json"]).is_file()
    assert Path(summary["artifacts"]["memory_json"]).is_file()
    assert Path(summary["artifacts"]["selfread_raw"]).is_file()
    assert Path(summary["artifacts"]["contact_sheet_png"]).is_file()

    # Subprocess execution of examples/quickstart_memorycard_demo.py
    cli_out = tmp_path / "cli_demo"
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "examples" / "quickstart_memorycard_demo.py"), "--out", str(cli_out)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"Demo CLI failed: {proc.stderr}"
    assert "MemoryCard Zero-GPU End-to-End Demo" in proc.stdout
    assert (cli_out / "retrieval_contact_sheet.png").is_file()
    assert (cli_out / "memory" / "demo_video.json").is_file()

    # If `memorycard-demo` console script is on PATH (or beside sys.executable), test it too
    bin_demo = Path(sys.executable).parent / "memorycard-demo"
    demo_cmd = str(bin_demo) if bin_demo.exists() else shutil.which("memorycard-demo")
    if demo_cmd:
        entry_out = tmp_path / "entry_demo"
        proc2 = subprocess.run(
            [demo_cmd, "--out", str(entry_out), "--quiet"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc2.returncode == 0, f"memorycard-demo failed: {proc2.stderr}"
        assert (entry_out / "retrieval_contact_sheet.png").is_file()
