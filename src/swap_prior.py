"""Label-free prior for one-word substitutions at an unchanged house number.

A pair (S1 a, record x) whose core names differ by exactly one token on each side (u in a only,
v in x only) and whose house numbers are equal is either a true copy whose name picked up a
substitution (noise) or a distractor that happened to keep the house number. The generator
shifts the house number of most distractors by a DISTRACTOR_OFFSET, so for every ordered pair
(u, v), per country, among the split's own top-1 retrieved pairs:
    n_off = substitutions whose house number moved up by an offset (almost all distractors)
    n_eq  = substitutions with an equal house number
    r     = share of distractors that carry the offset, estimated from one-word ADDITIONS (the
            generator's main recipe): their offset share (a lower bound, so the prior is conservative)
    distractors among n_eq  ~ n_off * (1 - r) / r
    prior(u, v) = 1 - (n_off * (1 - r) / r + k) / (n_eq + 2k)          (shrunk, k = 5)
No labels are used; the same computation runs on train (to check calibration against the labels)
and on test.

Usage:
  python swap_prior.py train <oof2_file> [floor]   calibration on train labels + macro F0.5 with the prior
  python swap_prior.py test  <scored_stack_file> <out_file> [floor]
     writes the scored pairs with p = max(p, prior) where the pair qualifies and prior >= floor
"""
import os
import sys
import time

import polars as pl

from config import WORK_DIR

OFFSETS = [1, 2, 3, 4, 5, 7, 9, 11, 13, 21]
K = 5.0


def tokens(split: str) -> pl.DataFrame:
    nm = pl.read_parquet(WORK_DIR / f"{split}_norm.parquet", columns=["nm_core", "ad_hn", "country"]).with_row_index("rid")
    return nm.select("rid", pl.col("nm_core").str.split(" ").alias("t"),
                     pl.col("ad_hn").cast(pl.Int64, strict=False).alias("h"), "country")


def diff(pairs: pl.DataFrame, t: pl.DataFrame) -> pl.DataFrame:
    t = t.with_columns(pl.col("rid").cast(pairs["r1"].dtype))
    return (pairs.join(t.rename({"rid": "r1", "t": "ta", "h": "ha"}), on="r1", how="left")
                 .join(t.rename({"rid": "r2", "t": "tx", "h": "hx"}).drop("country"), on="r2", how="left")
                 .with_columns(pl.col("ta").list.set_difference("tx").alias("ao"),
                               pl.col("tx").list.set_difference("ta").alias("xo"))
                 .with_columns(pl.col("ao").list.len().alias("na"), pl.col("xo").list.len().alias("nx"),
                               pl.when(pl.col("hx") == pl.col("ha")).then(pl.lit("eq"))
                                 .when((pl.col("hx") - pl.col("ha")).is_in(OFFSETS)).then(pl.lit("off"))
                                 .otherwise(None).alias("hn")))


def prior_table(split: str) -> tuple:
    t = tokens(split)
    top = pl.read_parquet(WORK_DIR / f"{split}_cand.parquet", columns=["r1", "r2", "rk2"]).filter(pl.col("rk2") == 1).select("r1", "r2")
    d = diff(top, t).filter(pl.col("hn").is_not_null())
    r = (d.filter((pl.col("na") == 0) & (pl.col("nx") == 1)).group_by("country")
          .agg((pl.col("hn") == "off").mean().alias("r")))
    sw = (d.filter((pl.col("na") == 1) & (pl.col("nx") == 1))
           .with_columns(pl.col("ao").list.first().alias("u"), pl.col("xo").list.first().alias("v"))
           .group_by("country", "u", "v").agg((pl.col("hn") == "off").sum().alias("n_off"), (pl.col("hn") == "eq").sum().alias("n_eq"))
           .join(r, on="country")
           .with_columns((1 - (pl.col("n_off") * (1 - pl.col("r")) / pl.col("r") + K) / (pl.col("n_eq") + 2 * K))
                         .clip(0, 1).cast(pl.Float32).alias("prior"))
           # only substitutions the split itself shows often enough to estimate reliably
           .filter(pl.col("n_off") + pl.col("n_eq") >= MIN_SUPPORT))
    print(f"[{split}] distractor offset rate r by country: {sorted(r.rows())}", flush=True)
    return t, sw


CLEAN = os.environ.get("SWAP_PRIOR_CLEAN", "1") == "1"
MIN_SUPPORT = int(os.environ.get("SWAP_PRIOR_MIN_N", 0))
# only override where the model rejects a substitution SYSTEMATICALLY: among the qualifying pairs of
# (country, u, v), the model's acceptance rate falls short of the prior by at least GAP
GAP = float(os.environ.get("SWAP_PRIOR_GAP", 0))
ACCEPT = float(os.environ.get("SWAP_PRIOR_ACCEPT", 0.731))  # v9 decision: logit shift -1, thr 0.5


def systematic(df: pl.DataFrame, pcol: str) -> pl.DataFrame:
    """Null the prior of (country, u, v) groups whose model acceptance rate is within GAP of the prior."""
    if GAP <= 0:
        return df
    g = (df.filter(pl.col("prior").is_not_null()).group_by("country", "u", "v")
           .agg(((pl.col(pcol) >= ACCEPT).mean()).alias("acc"), pl.col("prior").first().alias("pr"), pl.len().alias("ng")))
    keep = g.filter((pl.col("pr") - pl.col("acc") >= GAP) & (pl.col("ng") >= 10)).select("country", "u", "v", pl.lit(True).alias("_sys"))
    print(f"  systematic groups: {keep.height:,} ({keep.group_by('country').len().sort('country').rows()})", flush=True)
    return (df.join(keep, on=["country", "u", "v"], how="left")
              .with_columns(pl.when(pl.col("_sys")).then(pl.col("prior")).otherwise(None).alias("prior")).drop("_sys"))


def number_evidence(split: str) -> pl.DataFrame:
    """num_off_fwd / num_xonly of every candidate pair (add_features.py columns of the pair tables)."""
    pat = "train_pairs_f*.parquet" if split == "train" else "test_pairs_part*.parquet"
    return pl.concat([pl.read_parquet(f, columns=["r1", "r2", "num_off_fwd", "num_xonly"]) for f in sorted(WORK_DIR.glob(pat))])


def attach(pairs: pl.DataFrame, t, sw, split: str) -> pl.DataFrame:
    """pairs with column 'prior' (null unless a one-token substitution at an equal house number and,
    with CLEAN, no other number evidence: no offset on any number, no extra number on the record)."""
    d = diff(pairs.select("r1", "r2").unique(), t).filter((pl.col("na") == 1) & (pl.col("nx") == 1) & (pl.col("hn") == "eq"))
    d = (d.with_columns(pl.col("ao").list.first().alias("u"), pl.col("xo").list.first().alias("v"))
          .join(sw.select("country", "u", "v", "prior"), on=["country", "u", "v"], how="left").select("r1", "r2", "country", "u", "v", "prior"))
    if CLEAN:
        ev = number_evidence(split).with_columns(pl.col("r1").cast(d["r1"].dtype), pl.col("r2").cast(d["r2"].dtype))
        d = (d.join(ev, on=["r1", "r2"], how="left")
              .filter((pl.col("num_off_fwd") == 0) & (pl.col("num_xonly") == 0)).drop("num_off_fwd", "num_xonly"))
    return pairs.join(d, on=["r1", "r2"], how="left")


def train_check(oof2_file: str, floor: float):
    import tune_decision
    from tune_decision import BIG
    t0 = time.time()
    t, sw = prior_table("train")
    oof = pl.read_parquet(WORK_DIR / oof2_file)
    real = oof.with_columns((pl.col("r2").cast(pl.Int64) % BIG).cast(oof["r2"].dtype).alias("r2_real"))
    a = attach(real.select("r1", pl.col("r2_real").alias("r2")).unique(), t, sw, "train")
    real = real.join(a.rename({"r2": "r2_real"}), on=["r1", "r2_real"], how="left")
    orig = real.filter(pl.col("r2") == pl.col("r2_real"))
    sysd = systematic(orig.select("r1", "r2_real", "country", "u", "v", "prior", "p2"), "p2").select("r1", "r2_real", pl.col("prior").alias("_p"))
    real = real.join(sysd, on=["r1", "r2_real"], how="left").with_columns(pl.col("_p").alias("prior")).drop("_p")
    q = real.filter(pl.col("prior").is_not_null() & (pl.col("r2") == pl.col("r2_real")))
    print("calibration on train (one-token substitution, equal house number):")
    print(q.with_columns((pl.col("prior") * 10).floor().clip(0, 9).alias("bin")).group_by("country", "bin")
           .agg(pl.len(), pl.col("prior").mean().alias("prior"), pl.col("y").mean().alias("true_rate"), pl.col("p2").mean().alias("model_p2"))
           .sort("country", "bin"), flush=True)
    for fl in sorted({floor, 0.8, 0.9, 0.95}):
        out = real.with_columns(pl.when(pl.col("prior") >= fl).then(pl.max_horizontal("p2", "prior")).otherwise(pl.col("p2")).alias("p2"))
        out.drop("r2_real", "prior", "country", "u", "v").write_parquet(WORK_DIR / f"oof2_prior{fl}.parquet")
        print(f"--- floor {fl}: {(out['p2'] != real['p2']).sum():,} pair scores raised", flush=True)
        tune_decision.main(0.0, f"oof2_prior{fl}.parquet", "p2", save=False)
    print(f"({time.time() - t0:.0f}s)")


def test_apply(scored_file: str, out_file: str, floor: float):
    t, sw = prior_table("test")
    s = pl.read_parquet(WORK_DIR / scored_file)
    s = systematic(attach(s, t, sw, "test"), "p")
    up = pl.col("prior") >= floor
    print(s.filter(up).group_by("country").agg(pl.len(), (pl.col("p") < 0.731).sum().alias("below_threshold_before")).sort("country"))
    s.with_columns(pl.when(up).then(pl.max_horizontal("p", "prior")).otherwise(pl.col("p")).alias("p")).select("r1", "r2", "p").write_parquet(WORK_DIR / out_file)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train_check(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.9)
    else:
        test_apply(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 0.9)
