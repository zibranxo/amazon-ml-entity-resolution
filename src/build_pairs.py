"""Assemble model-ready pair tables (context + ambiguity + pair features [+ labels]).

Usage:
  python build_pairs.py train [folds]  -> WORK_DIR/train_pairs_f{fold}.parquet (default: all 5 folds)
  python build_pairs.py test    -> WORK_DIR/test_pairs_part{i}.parquet (processed in S1 chunks)
"""
import sys
import time

import numpy as np
import polars as pl

import features
from config import WORK_DIR
from io_utils import read_gt_pairs

FEAT_FIELDS = ["src", "country"] + features.FIELDS
MAX_RK2 = 10         # candidates kept per S2/S3 record before the matcher
MIN_REL2 = 0.35      # relative retrieval score floor (score / best score of the S2/S3 record)
MAX_RK2_EXT = 12     # ... extended to rank 12 for candidates close to the best one
MIN_REL2_EXT = 0.5
# (the address-only ranking channel of blocking.py adds <0.02% recall for +15% pairs: its scores
#  are kept as features only)
TRAIN_FOLDS = [0, 1, 2, 3, 4]


def normalise_scores(cand: pl.DataFrame, norm: pl.DataFrame) -> pl.DataFrame:
    """Divide retrieval scores by log2(1 + #S1 of the country): the weight of a key unique to one
    S1 entity. Makes absolute scores comparable between countries/splits of different size."""
    n1 = norm.filter(pl.col("src") == 1).group_by("country").agg(pl.len().alias("n1"))
    scale = (norm.select(pl.col("rid").alias("r1"), "country").join(n1, on="country")
                 .select("r1", (1.0 / (1 + pl.col("n1").cast(pl.Float64)).log(2)).cast(pl.Float32).alias("sc")))
    return (cand.join(scale, on="r1", how="left")
                .with_columns((pl.col("score") * pl.col("sc")).alias("score"),
                              (pl.col("score_a") * pl.col("sc")).alias("score_a")).drop("sc"))


def r2_stats(cand: pl.DataFrame) -> pl.DataFrame:
    best = cand.group_by("r2").agg(pl.col("score").max().alias("r2_best"),
                                   pl.col("score_a").max().alias("r2_best_a"),
                                   pl.len().cast(pl.UInt16).alias("r2_n"))
    second = cand.filter(pl.col("rk2") == 2).select("r2", pl.col("score").alias("r2_second"))
    return best.join(second, on="r2", how="left").with_columns(pl.col("r2_second").fill_null(0.0))


def context(sub: pl.DataFrame, r2s: pl.DataFrame) -> pl.DataFrame:
    """sub: candidates of a set of S1 entities (all of each entity's candidates)."""
    from blocking import FAMILIES
    c = sub.join(r2s, on="r2", how="left")
    c = c.with_columns(
        [((pl.col("fmask").cast(pl.Int32) & (1 << i)) > 0).cast(pl.Int8).alias("k_" + f)
         for i, f in enumerate(FAMILIES)] + [
        pl.len().over("r1").cast(pl.UInt16).alias("r1_n"),
        pl.col("score").rank("ordinal", descending=True).over("r1").cast(pl.UInt16).alias("rk1"),
        pl.col("score").max().over("r1").alias("r1_best")])
    c = c.with_columns(
        (pl.col("score") / pl.col("r2_best")).alias("s_rel2"),
        pl.when(pl.col("rk2") == 1).then(pl.col("score") - pl.col("r2_second"))
          .otherwise(pl.col("score") - pl.col("r2_best")).alias("s_margin2"),
        (pl.col("score") / pl.col("r1_best")).alias("s_rel1"),
        (pl.col("score_a") / pl.col("r2_best_a")).fill_nan(0.0).fill_null(0.0).alias("s_rel_a"))
    return c


def prefilter(c: pl.DataFrame) -> pl.DataFrame:
    return c.filter(((pl.col("rk2") <= MAX_RK2) & (pl.col("s_rel2") >= MIN_REL2))
                    | ((pl.col("rk2") <= MAX_RK2_EXT) & (pl.col("s_rel2") >= MIN_REL2_EXT)))


def add_ambiguity(c: pl.DataFrame, amb: pl.DataFrame) -> pl.DataFrame:
    a1 = amb.select(pl.col("rid").alias("r1"), pl.col("amb_name").alias("amb_name_a"),
                    pl.col("amb_addr").alias("amb_addr_a"), pl.col("amb_name_all").alias("amb_nall_a"))
    a2 = amb.select(pl.col("rid").alias("r2"), pl.col("amb_name").alias("amb_name_x"),
                    pl.col("amb_addr").alias("amb_addr_x"), pl.col("amb_name_all").alias("amb_nall_x"))
    return c.join(a1, on="r1", how="left").join(a2, on="r2", how="left")


def main(split: str, train_folds=TRAIN_FOLDS):
    t0 = time.time()
    norm = pl.read_parquet(WORK_DIR / f"{split}_norm.parquet",
                           columns=["entity_id"] + FEAT_FIELDS).with_row_index("rid")
    cand = normalise_scores(pl.read_parquet(WORK_DIR / f"{split}_cand.parquet"), norm)
    r2s = r2_stats(cand)
    amb = features.ambiguity_features(norm)
    idf_n, idf_a = features.build_idf(norm)
    enr = features.token_enrichment(norm, cand)
    for c, tab in enr[0].items():
        top = sorted(tab.items(), key=lambda z: -z[1])[:25]
        print(f"[{split}] {c}: {len(tab):,} x-only tokens scored; most distractor-like: "
              f"{[(t, round(e, 1)) for t, e in top]}", flush=True)
    print(f"[{split}] loaded {cand.height:,} candidates, idf ready ({time.time() - t0:.0f}s)", flush=True)
    s1 = norm.filter(pl.col("src") == 1).select("rid", "entity_id")
    if split == "train":
        folds = pl.read_parquet(WORK_DIR / "split.parquet")
        s1 = s1.join(folds, left_on="entity_id", right_on="s1")
        gt = read_gt_pairs()
        idmap = norm.select("rid", "entity_id")
        gt = (gt.join(idmap.rename({"rid": "r1", "entity_id": "s1"}), on="s1")
                .join(idmap.rename({"rid": "r2", "entity_id": "m"}), on="m")
                .select("r1", "r2", pl.lit(1, dtype=pl.Int8).alias("y")))
        gt.write_parquet(WORK_DIR / "train_gt_rid.parquet")
        groups = [(f"train_pairs_f{f}", s1.filter(pl.col("fold") == f)["rid"]) for f in train_folds]
    else:
        rids = s1["rid"]
        n = 6
        groups = [(f"test_pairs_part{i}", rids[i::n]) for i in range(n)]
        gt = None
    for name, rids in groups:
        sub = cand.filter(pl.col("r1").is_in(rids.implode()))
        c = prefilter(context(sub, r2s))
        c = add_ambiguity(c, amb)
        if gt is not None:
            c = c.join(gt, on=["r1", "r2"], how="left").with_columns(pl.col("y").fill_null(0))
        f = features.compute(c, norm, idf_n, idf_a, enr)
        f = features.add_number_edit_features(f, norm)
        f.write_parquet(WORK_DIR / f"{name}.parquet")
        print(f"[{split}] {name}: {f.height:,} pairs for {rids.len():,} S1 ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        main(sys.argv[1], [int(x) for x in sys.argv[2].split(",")])
    else:
        main(sys.argv[1])
