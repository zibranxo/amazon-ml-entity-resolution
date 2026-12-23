"""Score the test candidate pairs with the trained matcher, apply the decision rule and write
the two submission files (OUT_DIR/matching_results.tsv, OUT_DIR/candidate_pairs.tsv).

candidate_pairs.tsv is exactly the set of pairs the matcher runs inference on (the output of the
last blocking/filtering stage, build_pairs.prefilter); matching_results.tsv is a subset of it.

Usage: python predict.py [model_names] [--stack]
  model_names  comma-separated first-stage models whose probabilities are averaged
               (default: mA,mB -> WORK_DIR/mA.txt, WORK_DIR/mB.txt)
  --stack      re-score with the collective second stage (WORK_DIR/stack.txt, see stack.py)
The decision rule is read from WORK_DIR/decision.json (written by tune_decision.py) if present.
"""
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import polars as pl

import decide
from config import OUT_DIR, WORK_DIR
from io_utils import write_id_lists

DEFAULT_DECISION = {"rule": "expF", "empty_bias": 0.0, "extra_true": 0.0, "threshold": 0.5,
                    "logit_shift": 0.0}


def load_decision() -> dict:
    path = WORK_DIR / "decision.json"
    dec = dict(DEFAULT_DECISION)
    if path.exists():
        dec.update(json.load(open(path)))
    return dec


def apply_decision(pairs: pl.DataFrame, dec: dict) -> pl.DataFrame:
    from tune_decision import shift
    ex = decide.exclusive(shift(pairs.select("r1", "r2", "p"), dec["logit_shift"]), "p")
    if dec["rule"] == "expF":
        return decide.expected_f_select(ex, "p", empty_bias=dec["empty_bias"], extra_true=dec["extra_true"])
    return ex.filter(pl.col("p") >= dec["threshold"])


def id_lists(pairs: pl.DataFrame, idmap: pl.DataFrame) -> dict:
    """{S1 entity_id: [S2/S3 entity_ids sorted by decreasing probability]}"""
    m = (pairs.join(idmap.rename({"rid": "r1", "entity_id": "s1"}), on="r1")
              .join(idmap.rename({"rid": "r2", "entity_id": "m"}), on="r2")
              .sort(["r1", "p"], descending=[False, True])
              .group_by("s1", maintain_order=True).agg("m"))
    return dict(zip(m["s1"].to_list(), m["m"].to_list()))


def main(model_names="mA,mB", use_stack=False):
    t0 = time.time()
    dec = load_decision()
    models = [lgb.Booster(model_file=str(WORK_DIR / f"{m}.txt")) for m in model_names.split(",")]
    feats = models[0].feature_name()
    assert all(m.feature_name() == feats for m in models)
    scored = []
    for path in sorted(WORK_DIR.glob("test_pairs_part*.parquet")):
        df = pl.read_parquet(path, columns=["r1", "r2"] + feats)
        x = df.select(feats).to_numpy().astype(np.float32)
        p = np.mean([m.predict(x) for m in models], axis=0)
        scored.append(df.select("r1", "r2").with_columns(pl.Series("p", p.astype(np.float32))))
        print(f"scored {path.name}: {df.height:,} pairs ({time.time() - t0:.0f}s)", flush=True)
    pairs = pl.concat(scored)
    pairs.write_parquet(WORK_DIR / "test_scored.parquet")
    if use_stack:
        import stack
        base = pl.concat([pl.read_parquet(path, columns=["r1", "r2"] + stack.BASE)
                          for path in sorted(WORK_DIR.glob("test_pairs_part*.parquet"))])
        pairs = stack.apply(pairs, base).select("r1", "r2", pl.col("p2").alias("p"))
        pairs.write_parquet(WORK_DIR / "test_scored_stack.parquet")
        print(f"second stage applied ({time.time() - t0:.0f}s)", flush=True)
    sel = apply_decision(pairs, dec)

    ids = pl.read_parquet(WORK_DIR / "test_norm.parquet", columns=["entity_id", "src"]).with_row_index("rid")
    s1_ids = ids.filter(pl.col("src") == 1)["entity_id"].to_list()
    idmap = ids.select("rid", "entity_id")
    write_id_lists(OUT_DIR / "matching_results.tsv", "matched_entity_ids", s1_ids, id_lists(sel, idmap))
    write_id_lists(OUT_DIR / "candidate_pairs.tsv", "candidate_entity_ids", s1_ids, id_lists(pairs, idmap))
    n_match = sel.height
    n_empty = len(s1_ids) - sel["r1"].n_unique()
    print(f"decision {dec}: {n_match:,} matches for {len(s1_ids):,} S1 "
          f"({n_match / len(s1_ids):.2f} per S1, {n_empty / len(s1_ids):.2%} predicted singletons); "
          f"candidates {pairs.height / len(s1_ids):.2f} per S1 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else "mA,mB", "--stack" in sys.argv)
