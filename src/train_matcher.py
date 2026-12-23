"""Train the LightGBM matcher, produce out-of-fold predictions and evaluate the full decision
pipeline (macro F0.5 over every S1 entity of the evaluated folds).

Folds partition the S1 entities (split.parquet). Because an S2/S3 record may be retrieved by S1
entities of several folds, the exclusivity step is only faithful when *every* competing pair has
a prediction, so evaluation uses out-of-fold predictions of all folds (cross-fitting).

Usage:
  python train_matcher.py fit <model_name> <train_folds> <es_fold>   e.g. fit mA 1,2 0
  python train_matcher.py oof <model_name> <folds>                   e.g. oof mA 0,3,4
  python train_matcher.py eval <folds>                               e.g. eval 0,1,2,3,4
"""
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import polars as pl

import decide
from config import SEED, WORK_DIR

# r1_n / rk1 depend on how many S2/S3 records an S1 entity attracts, which differs between the
# training data (~4.7 S2/S3 records per S1) and the test data (~5.7): excluded to avoid shift.
DROP = {"r1", "r2", "y", "r1_n", "rk1", "fmask"}  # fmask is also expanded into k_* bits
PARAMS = dict(objective="binary", learning_rate=0.08, num_leaves=255, min_data_in_leaf=100,
              feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              max_bin=255, verbose=-1, seed=SEED, num_threads=0)


def load(folds, columns=None):
    return pl.concat([pl.read_parquet(WORK_DIR / f"train_pairs_f{f}.parquet", columns=columns)
                      for f in folds])


def feature_cols(df):
    return [c for c in df.columns if c not in DROP]


def fit(name, train_folds, es_fold, rounds=4000):
    t0 = time.time()
    tr = load(train_folds)
    feats = feature_cols(tr)
    ytr = tr["y"].to_numpy()
    xtr = tr.select(feats).to_numpy().astype(np.float32)
    del tr
    va = load([es_fold])
    yva = va["y"].to_numpy()
    xva = va.select(feats).to_numpy().astype(np.float32)
    del va
    print(f"[fit {name}] train {xtr.shape[0]:,} pairs (pos {ytr.sum():,}), es {xva.shape[0]:,}; "
          f"{len(feats)} features", flush=True)
    dtr = lgb.Dataset(xtr, ytr, feature_name=feats, free_raw_data=True)
    dva = lgb.Dataset(xva, yva, reference=dtr)
    model = lgb.train(PARAMS, dtr, num_boost_round=rounds, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])
    model.save_model(str(WORK_DIR / f"{name}.txt"), num_iteration=model.best_iteration)
    print(f"[fit {name}] done in {time.time() - t0:.0f}s, best iter {model.best_iteration}", flush=True)
    imp = sorted(zip(feats, model.feature_importance("gain", iteration=model.best_iteration)),
                 key=lambda z: -z[1])
    print("top features:", [(n, round(g / 1e3)) for n, g in imp[:30]], flush=True)
    return model


def oof(name, folds):
    model = lgb.Booster(model_file=str(WORK_DIR / f"{name}.txt"))
    feats = model.feature_name()
    for f in folds:
        df = load([f])
        p = model.predict(df.select(feats).to_numpy().astype(np.float32))
        df.select("r1", "r2", "y").with_columns(pl.Series("p", p.astype(np.float32))) \
          .write_parquet(WORK_DIR / f"oof_f{f}.parquet")
        print(f"[oof {name}] fold {f}: {df.height:,} pairs scored", flush=True)


def eval_data(folds):
    """S1 rids and true pairs of the evaluated folds, plus OOF predictions of all available folds."""
    split = pl.read_parquet(WORK_DIR / "split.parquet")
    ids = (pl.read_parquet(WORK_DIR / "train_norm.parquet", columns=["entity_id", "src"])
             .with_row_index("rid").filter(pl.col("src") == 1)
             .join(split, left_on="entity_id", right_on="s1"))
    s1 = ids.filter(pl.col("fold").is_in(list(folds)))
    gt = (pl.read_parquet(WORK_DIR / "train_gt_rid.parquet")
            .filter(pl.col("r1").is_in(s1["rid"].implode())).select("r1", "r2"))
    have = [f for f in range(5) if (WORK_DIR / f"oof_f{f}.parquet").exists()]
    pred = pl.concat([pl.read_parquet(WORK_DIR / f"oof_f{f}.parquet") for f in have])
    return s1["rid"].to_list(), gt, pred, have


def evaluate(folds):
    s1_rids, gt, pred, have = eval_data(folds)
    s1set = pl.Series(s1_rids).implode()
    print(f"[eval] folds {folds}: {len(s1_rids):,} S1, {gt.height:,} true pairs; "
          f"predictions available for folds {have} ({pred.height:,} pairs)")
    inside = pred.filter(pl.col("r1").is_in(s1set))
    print(f"  matcher-input recall {inside['y'].sum() / gt.height:.5f}")
    res = {}
    ex_all = decide.exclusive(pred.select("r1", "r2", "p"), "p")
    ex = ex_all.filter(pl.col("r1").is_in(s1set))
    ex_local = decide.exclusive(inside.select("r1", "r2", "p"), "p")
    for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
        res[f"thr{t}"] = decide.macro_f05(ex.filter(pl.col("p") >= t).select("r1", "r2"), gt, s1_rids)
    res["thr0.5_noexcl"] = decide.macro_f05(inside.filter(pl.col("p") >= 0.5).select("r1", "r2"), gt, s1_rids)
    res["thr0.5_localexcl"] = decide.macro_f05(ex_local.filter(pl.col("p") >= 0.5).select("r1", "r2"),
                                               gt, s1_rids)
    for b in [0.0, 0.02, 0.05]:
        sel = decide.expected_f_select(ex, "p", empty_bias=b)
        res[f"expF_b{b}"] = decide.macro_f05(sel.select("r1", "r2"), gt, s1_rids)
    for k, v in res.items():
        print(f"  {k}: macro F0.5 = {v:.5f}", flush=True)
    json.dump(res, open(WORK_DIR / f"eval_{''.join(map(str, folds))}.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fit":
        fit(sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4]))
    elif cmd == "oof":
        oof(sys.argv[2], [int(x) for x in sys.argv[3].split(",")])
    elif cmd == "eval":
        evaluate([int(x) for x in sys.argv[2].split(",")])
    else:
        raise SystemExit(__doc__)
