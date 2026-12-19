#!/usr/bin/env python3
"""30-second zero-GPU MemoryCard quickstart demo (0 GPU, 0 API key, 0 ffmpeg).

Usage:
    python examples/quickstart_memorycard_demo.py --out outputs/memorycard_demo
    # or after `pip install -e .`:
    memorycard-demo --out outputs/memorycard_demo
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow direct invocation via `python examples/quickstart_memorycard_demo.py`
# even before `pip install -e .`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from memorycard.demo import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
