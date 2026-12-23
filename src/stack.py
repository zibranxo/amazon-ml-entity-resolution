"""Second-stage (collective) matcher.

The first-stage matcher scores every candidate pair independently. The second stage re-scores
each pair using the first-stage probabilities of the *other* pairs around it:
  * competition for the S2/S3 record (other S1 entities claiming it; exclusivity),
  * the S1 entity's other candidates (how many confident matches it already has, overall and
    from the same source),
plus a handful of first-stage features. It is trained on out-of-fold first-stage predictions
(cross-fitting over the S1 folds). Because the collective features depend on how many distractor
records surround an entity, the training frame reproduces the test mixture by replicating the
candidate pairs of distractor records (see tune_decision.replicate_distractors).

Usage:
  python stack.py cv  [dup]     -> OOF second-stage predictions + macro F0.5 on the train folds
  python stack.py fit [dup]     -> WORK_DIR/stack.txt trained on all folds
"""
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import polars as pl

import decide
from config import SEED, WORK_DIR
from tune_decision import BIG

BASE = ["x_src", "a_x_empty", "amb_name_a", "amb_name_x", "amb_nall_x", "n_ov", "a_ov", "s_rel2",
        "rk2", "q_eq", "n_unm_a", "n_unm_x", "a_unm_x", "hn_eq", "num_jac", "hn_absdiff", "dx_max"]
# v6 pair tables carry the signed number-offset features of add_features.py
if os.environ.get("BER_V6") == "1":
    BASE = BASE + ["hn_soff", "num_off_fwd", "num_off_bwd"]
# v7 adds the swap-pair enrichment of add_swap.py
if os.environ.get("BER_V7") == "1":
    BASE = BASE + ["sw_max", "sw_n1"]
# cross-encoder score on the hard pairs (ce_train.py): OOF on train, mean of the fold models on test
# BER_CE = one group of fold models ("A,B") -> column ce; BER_CE2 = a second group -> column ce2
CE_GROUPS = [(col, [t for t in os.environ.get(env, "").split(",") if t]) for env, col in (("BER_CE", "ce"), ("BER_CE2", "ce2"))]


def add_ce(df: pl.DataFrame, split: str) -> pl.DataFrame:
    for col, tags in CE_GROUPS:
        if not tags:
            continue
        if split == "train":
            ce = pl.concat([pl.read_parquet(WORK_DIR / f"ce_{t}_oof.parquet") for t in tags])
        else:
            ce = (pl.concat([pl.read_parquet(WORK_DIR / f"ce_{t}_test.parquet") for t in tags])
                    .group_by("r1", "r2").agg(pl.col("ce").mean()))
        ce = ce.rename({"ce": col}).with_columns(pl.col("r1").cast(df["r1"].dtype), pl.col("r2").cast(df["r2"].dtype))
        df = df.join(ce, on=["r1", "r2"], how="left")
    return df


# Entity-level features (c1_*, e1_*, owner) are excluded: the test-like training mixture
# replicates distractor records, and features aggregated over an S1 entity's candidates could learn
# to recognise the replicas. Features aggregated over the candidates of an S2/S3 record (c2_*: the
# competition between S1 entities for the record) are unaffected by the replication.
EXCLUDE = ("c1_n", "c1_rank", "c1_sum_other", "c1_hi_other", "c1_max", "c1_max_other",
           "c1s_sum_other", "c1s_hi_other", "e1_sum_other", "e1_hi_other", "e1s_hi_other", "owner")
# With a training split that already has the test distractor rate (synth_distractors.py, no
# replication, dup 0) there are no replicas to recognise: BER_STACK_ENTITY=1 re-enables them.
if os.environ.get("BER_STACK_ENTITY") == "1":
    EXCLUDE = ()
PARAMS = dict(objective="binary", learning_rate=0.1, num_leaves=63, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              verbose=-1, seed=SEED, num_threads=0)


def collective(df: pl.DataFrame) -> pl.DataFrame:
    """df: r1, r2, p, x_src (+ BASE). Adds group features computed from first-stage p."""
    p = pl.col("p")
    hi = (p > 0.5).cast(pl.Float32)
    second = p.sort(descending=True).slice(1, 1).first()
    df = df.with_columns(
        pl.len().over("r2").cast(pl.Float32).alias("c2_n"),
        p.rank("ordinal", descending=True).over("r2").cast(pl.Float32).alias("c2_rank"),
        p.max().over("r2").alias("c2_max"),
        second.over("r2").fill_null(0.0).alias("c2_second"),
        (p.sum().over("r2") - p).alias("c2_sum_other"),
        pl.len().over("r1").cast(pl.Float32).alias("c1_n"),
        p.rank("ordinal", descending=True).over("r1").cast(pl.Float32).alias("c1_rank"),
        (p.sum().over("r1") - p).alias("c1_sum_other"),
        (hi.sum().over("r1") - hi).alias("c1_hi_other"),
        p.max().over("r1").alias("c1_max"),
        second.over("r1").fill_null(0.0).alias("c1_second"),
        (p.sum().over("r1", "x_src") - p).alias("c1s_sum_other"),
        (hi.sum().over("r1", "x_src") - hi).alias("c1s_hi_other"),
    )
    df = df.with_columns(
        pl.when(pl.col("c2_rank") == 1).then(pl.col("c2_second")).otherwise(pl.col("c2_max"))
          .alias("c2_max_other"),
        pl.when(pl.col("c1_rank") == 1).then(pl.col("c1_second")).otherwise(pl.col("c1_max"))
          .alias("c1_max_other"),
        (pl.col("c2_rank") == 1).cast(pl.Float32).alias("owner"),
    )
    own_p = pl.col("p") * pl.col("owner")
    own_hi = hi * pl.col("owner")
    df = df.with_columns(
        (pl.col("p") - pl.col("c2_max_other")).alias("c2_margin"),
        (own_p.sum().over("r1") - own_p).alias("e1_sum_other"),
        (own_hi.sum().over("r1") - own_hi).alias("e1_hi_other"),
        (own_hi.sum().over("r1", "x_src") - own_hi).alias("e1s_hi_other"),
        (pl.col("p").clip(1e-6, 1 - 1e-6).log() - (1 - pl.col("p").clip(1e-6, 1 - 1e-6)).log())
          .alias("logit_p"),
    )
    return df.drop("c2_second", "c1_second")


def features(df):
    return [c for c in df.columns if c not in ("r1", "r2", "y", "fold") + EXCLUDE]


def train_frame(dup: float) -> pl.DataFrame:
    """All OOF first-stage predictions joined with base features and the S1 fold; distractor
    pairs replicated `dup` times (integer part) to reproduce the test mixture."""
    parts = []
    for f in range(5):
        oof = pl.read_parquet(WORK_DIR / f"oof_f{f}.parquet")
        base = pl.read_parquet(WORK_DIR / f"train_pairs_f{f}.parquet", columns=["r1", "r2"] + BASE)
        parts.append(oof.join(base, on=["r1", "r2"]).with_columns(pl.lit(f, dtype=pl.Int8).alias("fold")))
    df = add_ce(pl.concat(parts), "train")
    matched = pl.read_parquet(WORK_DIR / "train_gt_rid.parquet")["r2"].unique()
    dis = df.filter(~pl.col("r2").is_in(matched.implode()))
    reps = [dis.with_columns((pl.col("r2").cast(pl.Int64) + (i + 1) * BIG).cast(pl.UInt32).alias("r2"))
            for i in range(int(dup))]
    return collective(pl.concat([df] + reps))


def _fit(tr, es, feats):
    dtr = lgb.Dataset(tr.select(feats).to_numpy().astype(np.float32), tr["y"].to_numpy(), feature_name=feats)
    des = lgb.Dataset(es.select(feats).to_numpy().astype(np.float32), es["y"].to_numpy(), reference=dtr)
    return lgb.train(PARAMS, dtr, 3000, valid_sets=[des], callbacks=[lgb.early_stopping(100, verbose=False)])


def cv(dup=1.0):
    t0 = time.time()
    df = train_frame(dup)
    feats = features(df)
    print(f"[stack] {df.height:,} pairs (distractor replication {dup}), {len(feats)} features "
          f"({time.time() - t0:.0f}s)", flush=True)
    preds = []
    for f in range(5):
        tr = df.filter(pl.col("fold") != f)
        es = tr.filter(pl.col("fold") == (f + 1) % 5)
        tr = tr.filter(pl.col("fold") != (f + 1) % 5)
        m = _fit(tr, es, feats)
        va = df.filter(pl.col("fold") == f)
        p2 = m.predict(va.select(feats).to_numpy().astype(np.float32), num_iteration=m.best_iteration)
        preds.append(va.select("r1", "r2", "y", "p").with_columns(pl.Series("p2", p2.astype(np.float32))))
        print(f"[stack] fold {f}: best iter {m.best_iteration} ({time.time() - t0:.0f}s)", flush=True)
    out = pl.concat(preds)
    out.write_parquet(WORK_DIR / "oof2.parquet")
    imp = sorted(zip(feats, m.feature_importance("gain")), key=lambda z: -z[1])
    print("top features:", [(n, round(g / 1e3)) for n, g in imp[:20]])
    evaluate(out)


def evaluate(out: pl.DataFrame):
    split = pl.read_parquet(WORK_DIR / "split.parquet")
    s1 = (pl.read_parquet(WORK_DIR / "train_norm.parquet", columns=["entity_id", "src"])
            .with_row_index("rid").filter(pl.col("src") == 1)
            .join(split, left_on="entity_id", right_on="s1"))
    s1_rids = s1["rid"].to_list()
    gt = pl.read_parquet(WORK_DIR / "train_gt_rid.parquet").select("r1", "r2")
    res = {}
    for col in ("p", "p2"):
        ex = decide.exclusive(out.select("r1", "r2", pl.col(col).alias("q")), "q")
        for t in (0.5, 0.6, 0.7, 0.8):
            res[f"{col}_thr{t}"] = decide.macro_f05(ex.filter(pl.col("q") >= t).select("r1", "r2"), gt, s1_rids)
        for b in (0.0, 0.02):
            sel = decide.expected_f_select(ex, "q", empty_bias=b)
            res[f"{col}_expF_b{b}"] = decide.macro_f05(sel.select("r1", "r2"), gt, s1_rids)
    for k, v in res.items():
        print(f"  {k}: macro F0.5 = {v:.5f}", flush=True)
    json.dump(res, open(WORK_DIR / "eval_stack.json", "w"), indent=1)


def fit(dup=1.0):
    df = train_frame(dup)
    feats = features(df)
    m = _fit(df.filter(pl.col("fold") != 0), df.filter(pl.col("fold") == 0), feats)
    m.save_model(str(WORK_DIR / "stack.txt"), num_iteration=m.best_iteration)
    print(f"[stack] final model: best iter {m.best_iteration}")


def apply(pairs: pl.DataFrame, base: pl.DataFrame) -> pl.DataFrame:
    """Test time: pairs (r1, r2, p) + base features -> adds p2 from WORK_DIR/stack.txt."""
    m = lgb.Booster(model_file=str(WORK_DIR / "stack.txt"))
    df = collective(add_ce(pairs.join(base, on=["r1", "r2"]), "test"))
    p2 = m.predict(df.select(m.feature_name()).to_numpy().astype(np.float32))
    return df.select("r1", "r2", "p").with_columns(pl.Series("p2", p2.astype(np.float32)))


if __name__ == "__main__":
    d = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    {"cv": cv, "fit": fit}[sys.argv[1]](d)
