# MemoryCard Project Page (EMNLP 2026 Main)

Official static project page for:

**MemoryCard: Topic-Aware Multi-Modal Clue Compression for Long-Video Question Answering**
Published in *Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP 2026 Main)*, pp. 12687–12709 · DOI [`10.18653/2026.emnlp-main.553`](https://doi.org/10.18653/2026.emnlp-main.553) · arXiv [`2606.05917`](https://arxiv.org/abs/2606.05917).

Live URL: **`https://neuir.github.io/MemoryCard/`**

## Structure

```text
MemoryCard (gh-pages)/
├── index.html          # Main static page (Highwire meta, JSON-LD, Quickstart, Tables, FAQ, Chinese summary, BibTeX)
├── llms.txt            # Machine-readable Markdown summary for AI assistants and crawlers
├── sitemap.xml         # XML sitemap
├── robots.txt          # Crawler directives
├── .nojekyll           # Disable Jekyll processing
├── css/styles.css      # Responsive dependency-free styles
├── js/main.js          # Interactive tabs, lightbox, and clipboard copy helpers
└── assets/
    ├── figure1-motivation.png
    ├── figure2-framework.png
    ├── figure3-category-wise.png
    ├── figure4-resolution.png
    ├── figure5-selection.png
    ├── figure6-selfread.png
    ├── figure7-retrieval.png
    ├── favicon.svg
    └── memorycard-paper.pdf
```

## Preview locally

```bash
python3 -m http.server 8000
```

Then visit `http://localhost:8000`.
