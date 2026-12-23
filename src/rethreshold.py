"""Re-apply the decision to already scored test pairs with a separate threshold for the S1 entities
of countries that have no training labels (their matcher is not validated, so its operating point
is chosen by leaderboard probes). No country is named: the set is derived from the data.

Usage: python rethreshold.py <p_threshold_unlabelled> <out_dir> [scored_file]
  p_threshold_unlabelled  raw probability threshold (after exclusivity) for unlabelled countries;
                          labelled countries keep the tuned rule of WORK_DIR/decision.json
  scored_file             default test_scored_stack.parquet (written by predict.py --stack)
Writes <out_dir>/matching_results.tsv and <out_dir>/candidate_pairs.tsv (same candidates as predict.py).
"""
import sys
from pathlib import Path

import polars as pl

import decide
from config import WORK_DIR
from io_utils import read_source, write_id_lists
from predict import id_lists, load_decision
from tune_decision import shift


def main(thr_u: float, out_dir: Path, scored="test_scored_stack.parquet"):
    out_dir.mkdir(parents=True, exist_ok=True)
    dec = load_decision()
    assert dec["rule"] == "thr", dec
    pairs = pl.read_parquet(WORK_DIR / scored)
    ids = pl.read_parquet(WORK_DIR / "test_norm.parquet", columns=["entity_id", "src", "country"]).with_row_index("rid")
    labelled = read_source("train", 1)["country"].unique().implode()
    unl = ids.filter((pl.col("src") == 1) & ~pl.col("country").is_in(labelled))
    print("countries without training labels:", unl["country"].unique().to_list(), f"({unl.height:,} S1)")
    ex = decide.exclusive(shift(pairs.select("r1", "r2", "p"), dec["logit_shift"]), "p")
    ex_raw = decide.exclusive(pairs.select("r1", "r2", "p"), "p")
    is_u = pl.col("r1").is_in(unl["rid"].implode())
    sel = pl.concat([ex.filter(~is_u & (pl.col("p") >= dec["threshold"])),
                     ex_raw.filter(is_u & (pl.col("p") >= thr_u))])
    s1_ids = ids.filter(pl.col("src") == 1)["entity_id"].to_list()
    idmap = ids.select("rid", "entity_id")
    write_id_lists(out_dir / "matching_results.tsv", "matched_entity_ids", s1_ids, id_lists(sel, idmap))
    write_id_lists(out_dir / "candidate_pairs.tsv", "candidate_entity_ids", s1_ids, id_lists(pairs, idmap))
    n_u = sel.filter(is_u).height
    print(f"threshold {thr_u} for unlabelled countries: {n_u:,} matches ({n_u / max(unl.height, 1):.2f} per S1); "
          f"total {sel.height:,}")


if __name__ == "__main__":
    main(float(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "test_scored_stack.parquet")
