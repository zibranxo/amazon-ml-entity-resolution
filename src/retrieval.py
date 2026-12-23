"""Run candidate retrieval for every country of a split.

Usage: python retrieval.py train|test [k] [ka]
Output: WORK_DIR/<split>_cand.parquet with columns
        r1, r2 (row ids into <split>_norm.parquet), score, nk, fmask, rk2, score_a, rk_a
"""
import sys
import time

import polars as pl

import blocking
from config import WORK_DIR

NEEDED = ["src", "country", "nm_core", "nm_sq", "ad_tok", "ad_hn", "ad_num"]


def main(split: str, k: int = 12, ka: int = 3):
    t0 = time.time()
    df = pl.read_parquet(WORK_DIR / f"{split}_norm.parquet", columns=NEEDED).with_row_index("rid")
    out = []
    for c in df["country"].unique().sort().to_list():
        sub = df.filter(pl.col("country") == c).drop("country")
        print(f"[{split}] {c}: {sub.height:,} records", flush=True)
        out.append(blocking.run_country(sub, k, ka))
        del sub
    cand = pl.concat(out)
    cand.write_parquet(WORK_DIR / f"{split}_cand.parquet")
    n1 = df.filter(pl.col("src") == 1).height
    print(f"[{split}] {cand.height:,} candidate pairs ({cand.height / n1:.1f} per S1) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12,
         int(sys.argv[3]) if len(sys.argv) > 3 else 3)
