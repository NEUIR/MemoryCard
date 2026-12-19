<div align="center">

# MemoryCard: Topic-Aware Multi-Modal Clue Compression for Long-Video Question Answering

**Qing Yang<sup>1</sup>, Pengcheng Huang<sup>1</sup>, Xinze Li<sup>1</sup>, Zhenghao Liu<sup>1,†</sup>, Yukun Yan<sup>2</sup>, Yu Gu<sup>1</sup>, Ge Yu<sup>1</sup>, Gang Li<sup>3</sup>, Maosong Sun<sup>2,4</sup>**

<sup>1</sup>Northeastern University · <sup>2</sup>Tsinghua University · <sup>3</sup>Digital China Group · <sup>4</sup>Jiangsu Collaborative Innovation Center for Language Ability  
<sup>†</sup>Corresponding Author

[![EMNLP 2026 Main](https://img.shields.io/badge/EMNLP%202026-Main%20Conference-1d4ed8.svg)](https://aclanthology.org/2026.emnlp-main.553/)
[![Project Page](https://img.shields.io/badge/Project-Page-0f766e.svg)](https://neuir.github.io/MemoryCard/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NEUIR/MemoryCard/blob/main/notebooks/MemoryCard_Quickstart.ipynb)
[![DOI](https://img.shields.io/badge/DOI-10.18653%2F2026.emnlp--main.553-2563eb.svg)](https://doi.org/10.18653/2026.emnlp-main.553)
[![Presentation Video](https://img.shields.io/badge/Presentation-Video-9333ea.svg)](https://aclanthology.org/2026.emnlp-main.553.mp4)
[![arXiv](https://img.shields.io/badge/arXiv-2606.05917-b31b1b.svg)](https://arxiv.org/abs/2606.05917)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Space-Live%20Demo-f59e0b.svg)](https://huggingface.co/spaces/chengpingan/long-video-qa-memory-compression)
[![HF Result Dataset](https://img.shields.io/badge/HF%20Dataset-Results%20Tables-ff9d00?logo=huggingface&logoColor=white)](https://huggingface.co/datasets/chengpingan/long-video-qa-memory-compression-results)
[![Zenodo DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25411830-1682d4?logo=zenodo&logoColor=white)](https://doi.org/10.5281/zenodo.25411830)
[![ModelScope Mirror](https://img.shields.io/badge/ModelScope-Results%20Mirror-624aff)](https://modelscope.cn/datasets/pingan1112321/long-video-qa-memory-compression-results)
[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-Results%20Dataset-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/burkina/memorycard-long-video-qa-results)
[![Kaggle Starter Notebook](https://img.shields.io/badge/Kaggle-Starter%20Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/burkina/starter-memorycard-multimodal-budget-latency)
[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a.svg)](LICENSE)

</div>

---

## ⚡ 30-Second One-Click Quickstart (Zero GPU, No Video Download)

Try the full 3-stage **MemoryCard** pipeline on **any CPU laptop or Free Google Colab** — **0 GPU, 0 API keys, 0 ffmpeg, < 2 seconds**:

- **In your browser**: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NEUIR/MemoryCard/blob/main/notebooks/MemoryCard_Quickstart.ipynb) or try the [Hugging Face Space](https://huggingface.co/spaces/chengpingan/long-video-qa-memory-compression)
- **Locally in 3 lines**:

```bash
git clone https://github.com/NEUIR/MemoryCard.git && cd MemoryCard
pip install -e .
memorycard-demo --out outputs/memorycard_demo
```

**What this executes locally (100% pure CPU: `pillow` + `numpy`):**
1. **Stage 1 (ASR Punctuation Merge)**: Merges timestamped word tokens into sentence-level utterances (`outputs/memorycard_demo/asr/demo_video.json`).
2. **Stage 2 (Self-Read Parsing, Strict Midpoint Alignment & Card Rendering)**: Exercises JSON parsing & truncated-JSON salvage, bounded `sanitize_sessions` (`16` sessions, exact `128` keyframes), strict midpoint ASR slicing (`0` cross-session transcript bleed), and renders `128` real JPEG Memory Cards (`120 px` header burning in `Slot / KF / Span @ ts`, `Topic`, and wrapped `Heard` ASR directly onto each frame) plus `memory/demo_video.json` and `selfread_raw/demo_video.txt`.
3. **Stage 3 (`4H + 8M + 32L` Multi-Resolution Retrieval & Temporal Reordering)**: Retrieves `44` cards (`4 High W/2 + 8 Mid W/4 + 32 Low W/8` = `+3.3%` visual tokens for `5.5×` more event cards vs 8 high-res frames), restores strict chronological order, and saves `outputs/memorycard_demo/retrieval_contact_sheet.png`.

<details>
<summary><b>🇨🇳 中文速览 & 一键复现（点击展开）</b></summary>

### 核心亮点（EMNLP 2026 Main）
- **核心痛点**：现有长视频 QA 方法大多依赖稀疏、孤立的抽帧（frame-centric），丢失事件上下文与语音线索，且每次提问都要重复编码长视频。
- **MemoryCard 方法**：无需额外训练（training-free），以**问题无关（question-agnostic）**的方式一次性自读整段视频与对齐 ASR 字幕，将视频划分为 `16–32` 个语义连贯的事件片段并分配 `128` 张关键帧；通过将**时间区间、事件主题（Topic）与严格中点对齐的语音内容（Heard）**直接渲染到每张关键帧顶部的 `120 px` 标题条上，生成统一的图像 **Memory Card**（不消耗额外文本 Token）。
- **多分辨率检索与时序重排**：在线问答时，使用 **LongCLIP-L** 检索 `44` 张记忆卡，按 **`4H (W/2) + 8M (W/4) + 32L (W/8)`** 分配分辨率并恢复原始时间顺序——相比 8 帧高分辨率基线仅增加 **+3.3%** 视觉 Token（2,852 vs 2,760），即可覆盖 **5.5×** 事件线索。
- **核心收益**：在冻结的 **Qwen2-VL-7B / Qwen3-VL-8B / MiniCPM-V-4.5** 上全面提点，其中 **MiniCPM-V-4.5 + MemoryCard** 在 **Video-MME** 达到 **67.2%**（+7.3）、**MLVU** 达到 **69.4%**（+12.4，**相对提升 +21.8%**）、**LongVideoBench** 达到 **62.0%**（+6.4）；在线单题推理延迟由 `39.7s` 降至 **`8.75s`**（**4.5× 加速**，单视频约 **9 题**即摊平一次性建库成本）。
- **直达入口**：[项目主页](https://neuir.github.io/MemoryCard/) · [交互式 HF Space](https://huggingface.co/spaces/chengpingan/long-video-qa-memory-compression) · [HF 结果数据集](https://huggingface.co/datasets/chengpingan/long-video-qa-memory-compression-results) · [Zenodo 永久 DOI](https://doi.org/10.5281/zenodo.25411830) · [ModelScope 魔搭镜像](https://modelscope.cn/datasets/pingan1112321/long-video-qa-memory-compression-results) · [Kaggle 数据集](https://www.kaggle.com/datasets/burkina/memorycard-long-video-qa-results) · [Kaggle 入门 Notebook](https://www.kaggle.com/code/burkina/starter-memorycard-multimodal-budget-latency)

### 零 GPU 30 秒本地一键体验
```bash
git clone https://github.com/NEUIR/MemoryCard.git && cd MemoryCard
pip install -e ".[dev]"
memorycard-demo --out outputs/memorycard_demo
pytest -vv
```

</details>

---

## Reproduction Recipes

| Recipe | Hardware | Command | Outputs |
|---|---|---|---|
| **Zero-GPU End-to-End Demo** | CPU only (`< 2s`) | `pip install -e . && memorycard-demo --out outputs/demo` | `asr/`, `cards/` (128 JPEGs), `memory/`, `selfread_raw/`, `retrieval_contact_sheet.png` |
| **CPU Smoke & Regression Suite** | CPU only (`< 5s`) | `pip install -e ".[dev]" && pytest -vv` | Verifies Stages 1–3, midpoint alignment, Eq. (13) budget, LongCLIP loader, shell & YAML hygiene |
| **Step 1 — Chunked ASR + Alignment** | 1+ GPU (`Qwen3-ASR-1.7B`) | `bash scripts/launch/run_step1_extract_asr.sh` | `OUT_ROOT/asr/{video_id}.json` |
| **Step 2 — Self-Read & Card Rendering** | 1+ GPU (`Qwen3-VL-8B`) | `bash scripts/launch/run_step2_build_memory.sh` | `OUT_ROOT/cards/{vid}/*.jpg`, `memory/{vid}.json`, `selfread_raw/{vid}.txt` |
| **Step 3 — Multi-Res Retrieval QA** | 1+ GPU (`LongCLIP-L` + VLM) | `MODEL_NAME=... bash scripts/launch/run_step3_eval_cards.sh` | Vendored `lmms_eval` logs & optional retrieval contact sheets |
| **Baselines (Image / Video 8-frame)** | 1+ GPU | `bash scripts/launch/run_baseline_{image,video}.sh` | Standard 8-frame uniform baseline evaluation logs |

---

## Overview

![MemoryCard Framework](figs/framework.png)

**MemoryCard** is a **training-free, question-agnostic video-memory augmentation framework** for long-video question answering. Instead of retrieving fragmented raw frames per question, MemoryCard constructs compact, reusable **event-level Memory Cards** once per video:

```text
Long Video (Built Once, Reused Across Unlimited Questions)
   │
   ├── Step 1: Extract Timestamped ASR (Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B)
   │       └── OUT_ROOT/asr/{video_id}.json
   │
   ├── Step 2: Question-Agnostic Self-Read & Unified Card Rendering (Qwen3-VL-8B)
   │       ├── OUT_ROOT/cards/{video_id}/slot_XXXX_kf_YY.jpg   (120px header + native frame)
   │       ├── OUT_ROOT/memory/{video_id}.json
   │       └── OUT_ROOT/selfread_raw/{video_id}.txt
   │
   └── Step 3: Question-Aware Retrieval, 4H+8M+32L Allocation & Temporal Reordering
           └── vendored lmms_eval ({qwen2_vl,qwen3_vl,minicpm_v}_w_cards_{videomme,mlvu,lvb})
```

---

## Verified EMNLP 2026 Results

### Table 1: Overall Accuracy (%) Across Long-Video QA Benchmarks

All answering VLM backbones remain **completely frozen**. MemoryCard delivers consistent gains across all three backbones and all duration buckets, achieving up to **+21.8% relative improvement** (`57.0 → 69.4` on MLVU with MiniCPM-V-4.5):

| Method | Size | #Frames / Cards | Video-MME Overall (17m) | Short (1.3m) | Medium (9m) | Long (41m) | MLVU (12m) | LongVideoBench (12m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Video-LLaVA | 7B | 8 | 39.9 | 45.3 | 38.0 | 36.2 | 47.3 | 39.1 |
| VideoChat2 | 7B | 8 | 39.5 | 48.3 | 37.0 | 33.2 | 44.5 | 39.3 |
| MovieChat+ | 7B | * | 44.5 | 49.3 | 44.5 | 39.7 | 31.2 | 40.4 |
| Video-XL | 7B | 128/256 | 55.5 | 64.0 | 53.2 | 49.2 | 64.9 | – |
| Frame-Voyager | 8B | 8 | 57.5 | 67.3 | 56.3 | 48.9 | 65.6 | – |
| LongVU | 7B | * | 60.9 | 64.7 | 58.2 | 59.5 | 65.4 | – |
| Qwen2-VL-Video | 7B | 8 | 53.0 | 64.1 | 49.3 | 45.6 | 55.6 | 51.0 |
| Qwen2-VL | 7B | 8 | 53.7 | 65.0 | 50.7 | 45.3 | 56.9 | 53.5 |
| **Qwen2-VL + MemoryCard** | 7B | **4H+8M+32L** | **60.5** (+6.8) | **69.7** | **61.0** | **50.9** | **65.7** (+8.8) | **58.4** (+4.9) |
| Qwen3-VL-Video | 8B | 8 | 56.6 | 67.7 | 51.7 | 50.3 | 56.9 | 54.8 |
| Qwen3-VL | 8B | 8 | 57.4 | 68.8 | 53.1 | 50.2 | 57.2 | 56.3 |
| **Qwen3-VL + MemoryCard** | 8B | **4H+8M+32L** | **64.7** (+7.3) | **72.2** | **64.8** | **54.7** | **66.5** (+9.3) | **60.1** (+3.8) |
| MiniCPM-V-4.5-Video | 8B | 8 | 59.7 | 68.4 | 58.9 | 51.8 | 58.9 | 56.3 |
| MiniCPM-V-4.5 | 8B | 8 | 59.9 | 69.6 | 58.2 | 52.0 | 57.0 | 55.6 |
| **MiniCPM-V-4.5 + MemoryCard** | 8B | **4H+8M+32L** | **67.2** (+7.3) | **76.0** | **67.6** | **58.0** | **69.4** (+12.4 / **+21.8% rel**) | **62.0** (+6.4) |

### Tables 5–6 & 12–13: Efficiency, Token Budget & Key Design Gains (Qwen3-VL-8B, Video-MME)

| Stage / Setting | Cost / Latency | Key Takeaway |
|---|---:|---|
| **Offline Card Construction** *(one-time / video)* | **263.1 s** | ASR `32.9 s` + Semantic Segmentation `80.3 s` + Gist & Frame Selection `145.2 s` + PIL Rendering `4.7 s` |
| **Online Per-Question QA (MemoryCard)** | **8.75 s / q** | `47.2 ms` LongCLIP-L retrieval + `8.7 s` answering (**4.5× faster** than Direct Video's `39.7 s / q`; **~9-question** break-even) |
| **Multi-Resolution Budget (Table 12)** | **2,852 tokens** | `4H+8M+32L` (`44` cards) = **+3.3%** visual tokens vs `8H` (`2,760` tokens) for **5.5×** event coverage (`64.7` vs `60.4`) |
| **Chronological Reordering (Table 13)** | **0 extra cost** | Restoring original temporal order beats relevance-rank order across all 3 backbones (`+2.1` to `+2.8` pts on Video-MME) |

---

## Released Resources & Mirrors

All verified EMNLP 2026 benchmark, ablation, and runtime result tables (Tables 1, 2, 5–6, 7, 12, and 13 CSVs + synthetic MemoryCard schema fixture, MIT licensed; no raw third-party videos redistributed) and interactive demos are mirrored across permanent open platforms:

| Resource | Description | Link |
| :--- | :--- | :--- |
| **Hugging Face Result Dataset** | Verified EMNLP 2026 CSV result tables & synthetic card schema fixture (`MIT`). | [🤗 long-video-qa-memory-compression-results](https://huggingface.co/datasets/chengpingan/long-video-qa-memory-compression-results) |
| **Zenodo Permanent Archive** | Archival snapshot with citable persistent DOI (`10.5281/zenodo.25411830`). | [Zenodo DOI](https://doi.org/10.5281/zenodo.25411830) |
| **ModelScope (魔搭) Mirror** | Public China mirror of the verified result tables & schema fixture. | [ModelScope Dataset](https://modelscope.cn/datasets/pingan1112321/long-video-qa-memory-compression-results) |
| **Kaggle Dataset & Notebook** | Public Kaggle result dataset plus an executable multi-resolution budget & latency analysis notebook. | [Kaggle Dataset](https://www.kaggle.com/datasets/burkina/memorycard-long-video-qa-results) · [Starter Notebook](https://www.kaggle.com/code/burkina/starter-memorycard-multimodal-budget-latency) |
| **Interactive Demos & Pages** | Live zero-GPU browser Space, Colab quickstart, and project page. | [🤗 HF Space](https://huggingface.co/spaces/chengpingan/long-video-qa-memory-compression) · [Project Page](https://neuir.github.io/MemoryCard/) · [Colab Quickstart](https://colab.research.google.com/github/NEUIR/MemoryCard/blob/main/notebooks/MemoryCard_Quickstart.ipynb) |

---

## Full GPU Pipeline Setup & Usage

### 1. Environment Installation

```bash
git clone https://github.com/NEUIR/MemoryCard.git
cd MemoryCard

# Option A (recommended, cross-platform): PyTorch + pip requirements
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -e .
pip install -r requirements.txt

# Option B (reference Linux x86_64 CUDA 11.8 Conda environment)
conda env create -f memorycard.yml
conda activate memorycard
pip install -e . --no-deps
```

External tools & checkpoints required for the full GPU pipeline:
- `ffmpeg` / `ffprobe` (audio chunk & keyframe extraction)
- **Stage 1**: [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) (`Qwen/Qwen3-ASR-1.7B` + `Qwen/Qwen3-ForcedAligner-0.6B`)
- **Stage 2**: `Qwen/Qwen3-VL-8B-Instruct`
- **Stage 3**: [Long-CLIP](https://github.com/beichenzbc/Long-CLIP) (`longclip-L.pt`) + answering VLM (`Qwen2-VL-7B-Instruct`, `Qwen3-VL-8B-Instruct`, or `MiniCPM-V-4_5`)

> **Note**: `MEMORYCARD_ROOT` and `LMMS_EVAL_ROOT` are automatically derived from the repository directory in all `scripts/launch/*.sh` scripts (using the vendored `lmms_eval/` in this repo).

### 2. Step 1 — Extract Timestamped ASR (`Qwen3-ASR`)

Both `.jsonl` and `.parquet` benchmark manifests are supported:

```bash
ASR_REPO_DIR=/path/to/Qwen3-ASR-main \
QWEN3_ASR_MODEL_DIR=/path/to/Qwen3-ASR-1.7B \
FORCED_ALIGNER_MODEL_DIR=/path/to/Qwen3-ForcedAligner-0.6B \
DATA_JSONL=/path/to/Video-MME/videomme/test-00000-of-00001.parquet \
VIDEO_DATA_DIR=/path/to/Video-MME/data \
OUT_ROOT=/path/to/output/videomme_memory \
bash scripts/launch/run_step1_extract_asr.sh
```

Produces `OUT_ROOT/asr/{video_id}.json`.

### 3. Step 2 — Build Memory Cards (`Qwen3-VL-8B-Instruct`)

```bash
QWEN3_VL_REPO=/path/to/Qwen3-VL-main \
VLM_MODEL_DIR=/path/to/Qwen3-VL-8B-Instruct \
DATA_JSONL=/path/to/Video-MME/videomme/test-00000-of-00001.parquet \
VIDEO_DATA_DIR=/path/to/Video-MME/data \
OUT_ROOT=/path/to/output/videomme_memory \
bash scripts/launch/run_step2_build_memory.sh
```

Produces:
- `OUT_ROOT/cards/{video_id}/slot_XXXX_kf_YY.jpg` (`120 px` header + native frame)
- `OUT_ROOT/memory/{video_id}.json`
- `OUT_ROOT/selfread_raw/{video_id}.txt`

### 4. Step 3 — Evaluate with Vendored `lmms_eval` & LongCLIP

Set the benchmark directory environment variable (`VIDEOMME_DIR`, `MLVU_DIR` / `MLVU_VIDEO_ROOT`, or `LONGVIDEOBENCH_DIR` / `LONGVIDEOBENCH_VIDEO_ROOT`) and choose any of the 9 registered model wrappers via `MODEL_NAME`:

```bash
MODEL_NAME=qwen3_vl_w_cards_videomme \
TASK_NAME=videomme \
PRETRAINED=/path/to/Qwen3-VL-8B-Instruct \
LONGCLIP_REPO=/path/to/Long-CLIP-main \
LONGCLIP_MODEL=/path/to/longclip-L.pt \
CARDS_ROOT=/path/to/output/videomme_memory/cards \
VIDEOMME_DIR=/path/to/Video-MME \
OUTPUT_PATH=/path/to/output/eval_logs \
DEBUG_DUMP_DIR="" \
bash scripts/launch/run_step3_eval_cards.sh
```

**Supported `MODEL_NAME` values (all 9 MemoryCard wrappers + baselines):**
- **Video-MME** (`TASK_NAME=videomme`): `qwen3_vl_w_cards_videomme`, `qwen2_vl_w_cards_videomme`, `minicpm_v_w_cards_videomme`
- **MLVU** (`TASK_NAME=mlvu`): `qwen3_vl_w_cards_mlvu`, `qwen2_vl_w_cards_mlvu`, `minicpm_v_w_cards_mlvu`
- **LongVideoBench** (`TASK_NAME=longvideobench_val_v`): `qwen3_vl_w_cards_lvb`, `qwen2_vl_w_cards_lvb`, `minicpm_v_w_cards_lvb`
- **Uniform 8-frame Baselines**: `qwen3_vl`, `qwen2_vl`, `minicpm_v_baseline` (via `scripts/launch/run_baseline_{image,video}.sh`)

> **Debug Contact Sheets**: By default Step 3 saves retrieval contact sheets under `OUTPUT_PATH/debug_retrieval_cards/{LOG_SUFFIX}/`. Export `DEBUG_DUMP_DIR=""` to disable.

---

## Citation

If you find MemoryCard useful in your research, please cite our **EMNLP 2026** paper:

```bibtex
@inproceedings{yang-etal-2026-memorycard,
    title = "{M}emory{C}ard: Topic-Aware Multi-Modal Clue Compression for Long-Video Question Answering",
    author = "Yang, Qing  and
      Huang, Pengcheng  and
      Li, Xinze  and
      Liu, Zhenghao  and
      Yan, Yukun  and
      Gu, Yu  and
      Yu, Ge  and
      Li, Gang  and
      Sun, Maosong",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Junyi Jessy  and
      Elliott, Desmond",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.553/",
    doi = "10.18653/2026.emnlp-main.553",
    pages = "12687--12709",
    ISBN = "979-8-89176-459-0"
}
```

Machine-readable citation metadata is also available in [`CITATION.cff`](CITATION.cff).

---

## License & Contact

- **License**: Released under the [MIT License](LICENSE). Original benchmark videos and annotations (Video-MME, MLVU, LongVideoBench) remain subject to their respective licenses and are not redistributed in this repository.
- **Contact**: For questions, suggestions, or bug reports, please open a GitHub issue or contact `yangqing_neu@outlook.com`.
