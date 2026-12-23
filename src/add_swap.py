"""Swap-pair enrichment: an unsupervised distractor signature for name-word SUBSTITUTIONS.

token_enrichment (features.py) scores each one-sided name token on its own. A generator that
swaps one word of a name for another (e.g. French 'club' <-> 'comite', 'ecole' <-> 'club'; US
'services' <-> 'systems') is diluted there, because the same tokens are also ordinary name words.
Here the ordered pair (u in the S1 name only, v in the S2/S3 name only) is scored with the same
shrunk log-enrichment, per split and country, from the split's own top-1 retrieved pairs: pairs
whose house number moved UP by a distractor offset (almost all distractors) against pairs with an
equal house number (mostly true copies):
    e(u, v) = log((n_off + k*r) / (n_eq + k)) - log(r),   r = N_off / N_eq   (per country)
No labels are used, so it is computed identically on train and test.

Pair features (tokens = nm_core; only pairs with <= 3 one-sided tokens on each side):
  sw_max  max e(u, v) over u in a-only x v in x-only (0 when no cross pair is scored; NaN when
          a side has no one-sided token or more than 3)
  sw_min  min e(u, v)
  sw_n1   1 when exactly one token differs on each side (a pure substitution)

Usage: python add_swap.py <norm_cand_dir> <src_pairs_dir> <dst_dir>
"""
import sys
import time
from pathlib import Path

import polars as pl

OFFSETS = [1, 2, 3, 4, 5, 7, 9, 11, 13, 21]
K = 5.0
MAX_SIDE = 3


def one_sided(pairs: pl.DataFrame, t: pl.DataFrame) -> pl.DataFrame:
    rid_t = pairs["r1"].dtype
    t = t.with_columns(pl.col("rid").cast(rid_t))
    return (pairs.join(t.rename({"rid": "r1", "t": "ta", "h": "ha"}).drop("country"), on="r1", how="left")
                 .join(t.rename({"rid": "r2", "t": "tx", "h": "hx"}), on="r2", how="left")
                 .with_columns(pl.col("ta").list.set_difference("tx").alias("ao"),
                               pl.col("tx").list.set_difference("ta").alias("xo")))


def enrichment(norm_t: pl.DataFrame, cand: pl.DataFrame) -> pl.DataFrame:
    top = cand.filter(pl.col("rk2") == 1).select("r1", "r2")
    d = one_sided(top, norm_t).with_columns(
        pl.when(pl.col("hx") == pl.col("ha")).then(0)
          .when((pl.col("hx") - pl.col("ha")).is_in(OFFSETS)).then(1).alias("off"))
    d = d.filter(pl.col("off").is_not_null() & pl.col("ao").list.len().is_between(1, MAX_SIDE)
                 & pl.col("xo").list.len().is_between(1, MAX_SIDE))
    tot = d.group_by("country").agg(pl.col("off").sum().alias("N1"), (1 - pl.col("off")).sum().alias("N0"))
    cr = (d.select("country", "off", pl.col("ao").alias("u"), "xo").explode("u").explode("xo").rename({"xo": "v"}))
    g = (cr.group_by("country", "u", "v").agg(pl.col("off").sum().alias("n1"), (1 - pl.col("off")).sum().alias("n0"))
           .join(tot, on="country").with_columns((pl.col("N1") / pl.col("N0")).alias("r"))
           .with_columns((((pl.col("n1") + K * pl.col("r")) / (pl.col("n0") + K)).log() - pl.col("r").log())
                         .cast(pl.Float32).alias("e"))
           .filter(pl.col("e").abs() > 0.05).select("country", "u", "v", "e", "n1", "n0"))
    return g


def apply(pairs: pl.DataFrame, norm_t: pl.DataFrame, g: pl.DataFrame) -> pl.DataFrame:
    j = one_sided(pairs.select("r1", "r2").with_row_index("i"), norm_t)
    na, nx = pl.col("ao").list.len(), pl.col("xo").list.len()
    ok = j.filter(na.is_between(1, MAX_SIDE) & nx.is_between(1, MAX_SIDE))
    cr = (ok.select("i", "country", pl.col("ao").alias("u"), "xo").explode("u").explode("xo").rename({"xo": "v"})
            .join(g.select("country", "u", "v", "e"), on=["country", "u", "v"], how="left")
            .group_by("i").agg(pl.col("e").max().fill_null(0.0).alias("sw_max"),
                               pl.col("e").min().fill_null(0.0).alias("sw_min")))
    f = (j.select("i", ((na == 1) & (nx == 1)).cast(pl.Int8).alias("sw_n1"))
          .join(cr, on="i", how="left").sort("i").drop("i"))
    assert f.height == pairs.height
    return pl.concat([pairs, f.select("sw_max", "sw_min", "sw_n1")], how="horizontal")


def main(base: Path, src: Path, dst: Path):
    t0 = time.time()
    dst.mkdir(parents=True, exist_ok=True)
    for split, pattern in (("train", "train_pairs_f*.parquet"), ("test", "test_pairs_part*.parquet")):
        nm = pl.read_parquet(base / f"{split}_norm.parquet", columns=["nm_core", "ad_hn", "country"]).with_row_index("rid")
        norm_t = nm.select("rid", pl.col("nm_core").str.split(" ").alias("t"),
                           pl.col("ad_hn").cast(pl.Int64, strict=False).alias("h"), "country")
        g = enrichment(norm_t, pl.read_parquet(base / f"{split}_cand.parquet", columns=["r1", "r2", "rk2"]))
        for c in g["country"].unique().sort().to_list():
            top = g.filter((pl.col("country") == c) & (pl.col("n1") + pl.col("n0") >= 100)).sort("e", descending=True)
            print(f"[{split}] {c}: {g.filter(pl.col('country') == c).height:,} swaps scored; most distractor-like "
                  f"{top.head(12).select('u', 'v', 'e', 'n1', 'n0').rows()}", flush=True)
        for path in sorted(src.glob(pattern)):
            out = apply(pl.read_parquet(path), norm_t, g)
            out.write_parquet(dst / path.name)
            msg = f"{path.name}: {out.height:,} pairs"
            if "y" in out.columns:
                msg += f"  mean sw_max by y {out.group_by('y').agg(pl.col('sw_max').mean()).sort('y').rows()}"
            print(msg, f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
