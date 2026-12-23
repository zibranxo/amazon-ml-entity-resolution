"""Signed number-offset features, added to existing pair tables (no rebuild).

The generator shifts a distractor's number UP from its parent S1 by one of DISTRACTOR_OFFSETS
(+1 ... +21, each about equally often, on the training distractors); the reverse direction is ~40x
rarer. In India the shifted number is often not the first one (flat / plot / door numbers), so it is
invisible to the house-number features, which only look at the first digit run.

Features (a = S1 side, x = S2/S3 side, numbers = ad_num digit runs):
  hn_sdiff     hx - ha (signed; NaN when either is missing)
  hn_soff      hx - ha in OFFSETS (1), not (0), missing (-1)
  num_off_fwd  some number only in x minus some number only in a is in OFFSETS
  num_off_bwd  the reverse (a - x in OFFSETS: typo-like)
  num_xonly, num_aonly   counts of numbers present on one side only

Usage: python add_features.py <src_work_dir> <dst_work_dir>
  reads train_pairs_f*.parquet / test_pairs_part*.parquet (+ *_norm.parquet) from src and writes
  the extended tables to dst.
"""
import sys
import time
from pathlib import Path

import polars as pl

OFFSETS = [1, 2, 3, 4, 5, 7, 9, 11, 13, 21]


def nums(norm_path: Path) -> pl.DataFrame:
    return (pl.read_parquet(norm_path, columns=["ad_num", "ad_hn"]).with_row_index("rid")
              .select("rid",
                      pl.col("ad_num").str.split(" ").list.eval(pl.element().cast(pl.Int64, strict=False))
                        .list.drop_nulls().list.unique().alias("n"),
                      pl.col("ad_hn").cast(pl.Int64, strict=False).alias("h")))


def extend(pairs: pl.DataFrame, nm: pl.DataFrame) -> pl.DataFrame:
    rid_t = pairs["r1"].dtype
    nm = nm.with_columns(pl.col("rid").cast(rid_t))
    j = (pairs.select("r1", "r2").with_row_index("i")
              .join(nm.rename({"rid": "r1", "n": "na", "h": "ha"}), on="r1", how="left")
              .join(nm.rename({"rid": "r2", "n": "nx", "h": "hx"}), on="r2", how="left")
              .with_columns(pl.col("nx").list.set_difference("na").alias("xo"),
                            pl.col("na").list.set_difference("nx").alias("ao")))
    xo = j.select("i", pl.col("xo").alias("v")).explode("v").drop_nulls()
    ao = j.select("i", pl.col("ao").alias("w")).explode("w").drop_nulls()
    cross = xo.join(ao, on="i").with_columns((pl.col("v") - pl.col("w")).alias("d"))
    flags = cross.group_by("i").agg(pl.col("d").is_in(OFFSETS).any().cast(pl.Int8).alias("num_off_fwd"),
                                    (-pl.col("d")).is_in(OFFSETS).any().cast(pl.Int8).alias("num_off_bwd"))
    sd = (pl.col("hx") - pl.col("ha"))
    f = (j.select("i",
                  sd.cast(pl.Float32).alias("hn_sdiff"),
                  pl.when(sd.is_null()).then(-1).otherwise(sd.is_in(OFFSETS).cast(pl.Int8)).cast(pl.Int8)
                    .alias("hn_soff"),
                  pl.col("xo").list.len().fill_null(0).cast(pl.Int16).alias("num_xonly"),
                  pl.col("ao").list.len().fill_null(0).cast(pl.Int16).alias("num_aonly"))
          .join(flags, on="i", how="left")
          .with_columns(pl.col("num_off_fwd").fill_null(0), pl.col("num_off_bwd").fill_null(0))
          .sort("i").drop("i"))
    assert f.height == pairs.height
    return pl.concat([pairs, f], how="horizontal")


def main(src: Path, dst: Path):
    t0 = time.time()
    dst.mkdir(parents=True, exist_ok=True)
    for split, pattern in (("train", "train_pairs_f*.parquet"), ("test", "test_pairs_part*.parquet")):
        files = sorted(src.glob(pattern))
        if not files:
            continue
        nm = nums(src / f"{split}_norm.parquet")
        for path in files:
            out = extend(pl.read_parquet(path), nm)
            out.write_parquet(dst / path.name)
            msg = f"{path.name}: {out.height:,} pairs"
            if "y" in out.columns:
                g = out.group_by("y").agg(pl.col("num_off_fwd").mean(), (pl.col("hn_soff") == 1).mean().alias("hn_soff"),
                                          pl.col("num_off_bwd").mean()).sort("y")
                msg += f"  rates by label {g.rows()}"
            print(msg, f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
