"""Replace the cross-encoder test scores of the countries without training labels by the mean score
of the language-adapted cross-encoders; labelled countries keep theirs.

Usage: python ce_stitch.py <src_work_dir> <dst_work_dir> <tags e.g. L0,L1,L2,L3,L4> <new tags e.g. FR0,FR1>
  reads <src>/ce_{tag}_test.parquet and <src>/ce_{new}_test.parquet, writes <dst>/ce_{tag}_test.parquet
"""
import os
import sys
from pathlib import Path

import polars as pl

from io_utils import read_source


def main(src: Path, dst: Path, tags: list, new: list):
    ids = pl.read_parquet(dst / "test_norm.parquet", columns=["src", "country"]).with_row_index("r1")
    labelled = read_source("train", 1)["country"].unique().implode()
    unl = ids.filter((pl.col("src") == 1) & ~pl.col("country").is_in(labelled))["r1"]
    if os.environ.get("STITCH_ALL") == "1":  # adapted scores for every country
        unl = ids.filter(pl.col("src") == 1)["r1"]
    nw = pl.concat([pl.read_parquet(src / f"ce_{t}_test.parquet") for t in new]).group_by("r1", "r2").agg(pl.col("ce").mean().alias("ce_new"))
    for t in tags:
        old = pl.read_parquet(src / f"ce_{t}_test.parquet")
        o = old.join(nw.with_columns(pl.col("r1").cast(old["r1"].dtype), pl.col("r2").cast(old["r2"].dtype)), on=["r1", "r2"], how="left")
        is_u = pl.col("r1").is_in(unl.cast(old["r1"].dtype).implode())
        out = o.select("r1", "r2", pl.when(is_u & pl.col("ce_new").is_not_null()).then(pl.col("ce_new")).otherwise(pl.col("ce")).alias("ce"))
        u = o.filter(is_u)
        print(f"{t}: {u.height:,} unlabelled-country pairs; ce mean old {u['ce'].mean():.4f} new {u['ce_new'].mean():.4f}; "
              f"corr {u.select(pl.corr('ce', 'ce_new')).item():.3f}", flush=True)
        (dst / f"ce_{t}_test.parquet").unlink(missing_ok=True)
        out.write_parquet(dst / f"ce_{t}_test.parquet")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(","), sys.argv[4].split(","))
