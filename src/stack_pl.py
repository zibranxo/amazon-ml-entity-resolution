"""Second stage adapted to countries without training labels by self-training: the train frame
(labels) plus the unlabelled countries' CONFIDENT test pairs with pseudo-labels from the current
second stage (p2 >= HI -> 1, p2 <= LO -> 0). Early stopping on labelled fold 0, as stack.fit. The
adapted model rescores only the unlabelled countries; labelled countries keep their scores.

Usage: python stack_pl.py <scored_stack_in> <scored_out> [HI] [LO]
"""
import sys
import time

import lightgbm as lgb
import numpy as np
import polars as pl

import stack
from config import WORK_DIR
from io_utils import read_source


def main(src: str, dst: str, hi=0.97, lo=0.03):
    t0 = time.time()
    tr = stack.train_frame(1.0)
    feats = stack.features(tr)
    ids = pl.read_parquet(WORK_DIR / "test_norm.parquet", columns=["src", "country"]).with_row_index("r1")
    labelled = read_source("train", 1)["country"].unique().implode()
    unl = ids.filter((pl.col("src") == 1) & ~pl.col("country").is_in(labelled))["r1"]
    pairs = pl.read_parquet(WORK_DIR / "test_scored.parquet")
    base = pl.concat([pl.read_parquet(f, columns=["r1", "r2"] + stack.BASE) for f in sorted(WORK_DIR.glob("test_pairs_part*.parquet"))])
    te = stack.collective(stack.add_ce(pairs.join(base, on=["r1", "r2"]), "test"))
    cur = pl.read_parquet(WORK_DIR / src).select("r1", "r2", pl.col("p").alias("p2_cur"))
    te = te.join(cur, on=["r1", "r2"], how="left")
    is_u = pl.col("r1").is_in(unl.implode())
    ps = (te.filter(is_u & ((pl.col("p2_cur") >= hi) | (pl.col("p2_cur") <= lo)))
            .with_columns((pl.col("p2_cur") >= hi).cast(tr["y"].dtype).alias("y"), pl.lit(-1, dtype=pl.Int8).alias("fold")))
    print(f"pseudo-labelled pairs: {ps.height:,} ({ps['y'].mean():.3f} positive) of {te.filter(is_u).height:,} "
          f"unlabelled-country pairs ({time.time() - t0:.0f}s)", flush=True)
    fit = pl.concat([tr.filter(pl.col("fold") != 0).select(feats + ["y"]), ps.select(feats + ["y"])])
    m = stack._fit(fit, tr.filter(pl.col("fold") == 0), feats)
    print(f"adapted stack: best iter {m.best_iteration} ({time.time() - t0:.0f}s)", flush=True)
    p2 = m.predict(te.select(feats).to_numpy().astype(np.float32), num_iteration=m.best_iteration)
    te = te.with_columns(pl.Series("p_new", p2.astype(np.float32)))
    out = te.select("r1", "r2", pl.when(is_u).then(pl.col("p_new")).otherwise(pl.col("p2_cur")).alias("p"))
    u = te.filter(is_u)
    for t in (0.5, 0.7, 0.85):
        print(f"  unlabelled pairs >= {t}: before {(u['p2_cur'] >= t).sum():,}  after {(u['p_new'] >= t).sum():,}")
    print(f"  mid band 0.2-0.95: before {((u['p2_cur'] > 0.2) & (u['p2_cur'] < 0.95)).sum():,} "
          f"after {((u['p_new'] > 0.2) & (u['p_new'] < 0.95)).sum():,}")
    out.write_parquet(WORK_DIR / dst)
    print(f"wrote {dst} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], float(a[3]) if len(a) > 3 else 0.97, float(a[4]) if len(a) > 4 else 0.03)
