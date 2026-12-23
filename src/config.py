"""Paths and global constants for the business entity resolution pipeline."""
import multiprocessing as mp
import os
from pathlib import Path

# Worker pools must not fork a process that already runs polars threads (deadlock risk on Linux);
# spawn is also what the pipeline was developed with on Windows.
if mp.get_start_method(allow_none=True) is None:
    mp.set_start_method("spawn")

ROOT = Path(__file__).resolve().parents[1]

# Challenge dataset directory containing train/ and test/.
DATA_DIR = Path(os.environ.get("BER_DATA_DIR", ROOT / "dataset"))
# Scratch directory for normalized records, candidates, features, and models.
WORK_DIR = Path(os.environ.get("BER_WORK_DIR", ROOT / "work"))
# Directory for the two submission files.
OUT_DIR = Path(os.environ.get("BER_OUT_DIR", ROOT / "output"))

N_JOBS = int(os.environ.get("BER_N_JOBS", max(1, (os.cpu_count() or 4) - 2)))
SEED = 2026

for _d in (WORK_DIR, OUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def source_path(split: str, src: int) -> Path:
    return DATA_DIR / split / f"{split}_source{src}.tsv"


def gt_path() -> Path:
    return DATA_DIR / "train" / "train_ground_truth.tsv"
