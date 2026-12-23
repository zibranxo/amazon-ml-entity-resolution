"""Choose the decision rule on out-of-fold predictions of all training S1 entities and store it in
WORK_DIR/decision.json (read by predict.py).

Candidates: a global probability threshold after exclusivity, or the expected-F0.5 subset
selection with an optional bias for the empty prediction, each after an optional logit shift of
the probabilities.

Test-like mixture. The test split contains about twice as many distractor records (S2/S3 records
that match no S1 entity) per S1 entity as the training split (estimated per country from the
distractor house-number signature, see features.DISTRACTOR_OFFSETS). To tune the decision for
that mixture, every training candidate pair whose S2/S3 record is a distractor is replicated
(`--dup` extra copies; a fractional part replicates a random subset), which reproduces the test
ratio of distractor to genuine records per entity without touching the labels of the entities.

Usage: python tune_decision.py [--dup 1.0] [--pred oof2.parquet --col p2]
"""
import argparse
import json

import numpy as np
import polars as pl

import decide
from config import SEED, WORK_DIR

BIG = 20_000_000  # > number of records of a split; offsets the ids of replicated distractors


def replicate_distractors(pred: pl.DataFrame, matched_r2: pl.Series, dup: float) -> pl.DataFrame:
    dis = pred.filter(~pl.col("r2").is_in(matched_r2.implode()))
    parts = [pred]
    whole = int(np.floor(dup))
    for i in range(whole):
        parts.append(dis.with_columns((pl.col("r2").cast(pl.Int64) + (i + 1) * BIG).cast(pl.UInt32).alias("r2")))
    frac = dup - whole
    if frac > 0:
        r2s = dis["r2"].unique()
        keep = r2s.sample(fraction=frac, seed=SEED)
        parts.append(dis.filter(pl.col("r2").is_in(keep.implode()))
                        .with_columns((pl.col("r2").cast(pl.Int64) + (whole + 1) * BIG).cast(pl.UInt32).alias("r2")))
    return pl.concat(parts)


def shift(pred: pl.DataFrame, s: float) -> pl.DataFrame:
    if s == 0:
        return pred
    p = pl.col("p").clip(1e-7, 1 - 1e-7)
    return pred.with_columns((1 / (1 + (-((p / (1 - p)).log() + s)).exp())).cast(pl.Float32).alias("p"))


def main(dup=1.0, pred_file=None, col="p", pred_dir=None, save=True):
    split = pl.read_parquet(WORK_DIR / "split.parquet")
    s1 = (pl.read_parquet(WORK_DIR / "train_norm.parquet", columns=["entity_id", "src"])
            .with_row_index("rid").filter(pl.col("src") == 1)
            .join(split, left_on="entity_id", right_on="s1"))
    s1_rids = s1["rid"].to_list()
    gt = pl.read_parquet(WORK_DIR / "train_gt_rid.parquet").select("r1", "r2")
    if pred_file:
        pred = pl.read_parquet(WORK_DIR / pred_file)
    else:
        d = WORK_DIR / pred_dir if pred_dir else WORK_DIR
        pred = pl.concat([pl.read_parquet(d / f"oof_f{f}.parquet") for f in range(5)])
    pred = pred.select("r1", "r2", pl.col(col).alias("p"))
    mixes = {0.0: pred}
    if dup > 0:
        mixes[dup] = replicate_distractors(pred, gt["r2"].unique(), dup)
    results = []
    for d, pr in mixes.items():
        print(f"--- distractor replication {d}: {pr.height:,} pairs", flush=True)
        for s in [0.0, -0.35, -0.7, -1.0]:
            ex = decide.exclusive(shift(pr, s), "p")
            for t in [0.4, 0.5, 0.6, 0.7]:
                f = decide.macro_f05(ex.filter(pl.col("p") >= t).select("r1", "r2"), gt, s1_rids)
                results.append((d, {"rule": "thr", "threshold": t, "logit_shift": s}, f))
                print(f"shift {s:+.2f} thr {t:.2f}: {f:.5f}", flush=True)
            for b in [0.0, 0.02]:
                sel = decide.expected_f_select(ex, "p", empty_bias=b)
                f = decide.macro_f05(sel.select("r1", "r2"), gt, s1_rids)
                results.append((d, {"rule": "expF", "empty_bias": b, "extra_true": 0.0, "logit_shift": s}, f))
                print(f"shift {s:+.2f} expF bias {b:+.2f}: {f:.5f}", flush=True)
    target = dup if dup > 0 else 0.0
    _, best, fbest = max((r for r in results if r[0] == target), key=lambda r: r[2])
    same = [f for d, c, f in results if d == 0.0 and c == best]
    best = dict(best, valid_macro_f05=round(fbest, 6), distractor_replication=target,
                valid_macro_f05_train_mix=round(same[0], 6) if same else None)
    if save:
        json.dump(best, open(WORK_DIR / "decision.json", "w"), indent=1)
    print("best:", best)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dup", type=float, default=1.0)
    ap.add_argument("--pred", default=None)
    ap.add_argument("--col", default="p")
    ap.add_argument("--dir", default=None, help="folder (inside WORK_DIR) holding oof_f*.parquet")
    ap.add_argument("--nosave", action="store_true")
    a = ap.parse_args()
    main(a.dup, a.pred, a.col, a.dir, not a.nosave)
