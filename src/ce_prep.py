"""Cross-encoder data: the HARD candidate pairs (first-stage uncertain or contested) of train and
test, as raw 'name ; address' text pairs, pre-tokenised for xlm-roberta (so the GPU job only pads).

A pair is hard when its first-stage probability p is in [P_LO, P_HI], or p >= P_LO and its S2/S3
record is contested (another S1 has p >= 0.05). The same rule is applied to train (cross-fitted
OOF p) and test (averaged first-stage p), so the cross-encoder score is a feature defined on the
same subset in both. Train also gets a random EASY_FRAC sample of the other pairs (training only).

Usage: python ce_prep.py <model_dir>
  reads WORK_DIR/oof_f*.parquet, WORK_DIR/test_scored.parquet, *_norm.parquet, split.parquet
  writes WORK_DIR/ce_train.parquet (r1, r2, y, fold, hard, ids) and WORK_DIR/ce_test.parquet
"""
import sys
import time

import numpy as np
import polars as pl
from transformers import AutoTokenizer

from config import SEED, WORK_DIR
from io_utils import read_all

P_LO, P_HI = 0.01, 0.99
EASY_FRAC = float(__import__('os').environ.get('CE_EASY_FRAC', 0.03))
MAX_LEN = 128


def hard_flag(pr: pl.DataFrame) -> pl.DataFrame:
    second = pl.col("p").sort(descending=True).slice(1, 1).first()
    pr = pr.with_columns(second.over("r2").fill_null(0.0).alias("_s"), pl.col("p").max().over("r2").alias("_m"))
    other = pl.when(pl.col("p") == pl.col("_m")).then(pl.col("_s")).otherwise(pl.col("_m"))
    return pr.with_columns((((pl.col("p") >= P_LO) & (pl.col("p") <= P_HI))
                            | ((pl.col("p") >= P_LO) & (other >= 0.05))).alias("hard")).drop("_s", "_m")


def texts(split: str) -> list:
    raw = read_all(split)
    n = raw["business_name"].fill_null("").str.replace_all(r"\s+", " ").str.strip_chars()
    a = raw["business_address"].fill_null("").str.replace_all(r"\s+", " ").str.strip_chars()
    return (n + " ; " + a).to_list()


def tokenise(tok, pairs: pl.DataFrame, txt: list) -> pl.DataFrame:
    r1, r2 = pairs["r1"].to_list(), pairs["r2"].to_list()
    ids = []
    step = 200_000
    for s in range(0, len(r1), step):
        enc = tok([txt[i] for i in r1[s:s + step]], [txt[i] for i in r2[s:s + step]],
                  truncation="longest_first", max_length=MAX_LEN)
        ids.extend(enc["input_ids"])
    return pairs.with_columns(pl.Series("ids", ids, dtype=pl.List(pl.UInt32)))


def main(model_dir: str):
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_dir)
    rng = np.random.default_rng(SEED)
    # ---- train: OOF first-stage p of all folds, fold of the S1 entity
    oof = pl.concat([pl.read_parquet(WORK_DIR / f"oof_f{f}.parquet").with_columns(pl.lit(f, dtype=pl.Int8).alias("fold"))
                     for f in range(5)])
    tr = hard_flag(oof)
    easy = rng.random(tr.height) < EASY_FRAC
    tr = tr.filter(pl.col("hard") | pl.Series(easy)).select("r1", "r2", "y", "p", "fold", "hard")
    print(f"train: {tr.height:,} pairs ({tr['hard'].sum():,} hard, {tr['y'].mean():.3f} positive) "
          f"({time.time() - t0:.0f}s)", flush=True)
    tr = tokenise(tok, tr, texts("train"))
    tr.write_parquet(WORK_DIR / "ce_train.parquet")
    print(f"train tokenised, mean length {tr['ids'].list.len().mean():.1f} ({time.time() - t0:.0f}s)", flush=True)
    # ---- test: averaged first-stage p
    te = hard_flag(pl.read_parquet(WORK_DIR / "test_scored.parquet")).filter(pl.col("hard")).select("r1", "r2", "p")
    print(f"test: {te.height:,} hard pairs ({time.time() - t0:.0f}s)", flush=True)
    te = tokenise(tok, te, texts("test"))
    te.write_parquet(WORK_DIR / "ce_test.parquet")
    print(f"test tokenised ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
