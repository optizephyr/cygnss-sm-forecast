"""Run with python -m scripts.run_batch3_cross_region --dry-run to preview."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.train.batches import main

if __name__ == "__main__":
    main(3)
