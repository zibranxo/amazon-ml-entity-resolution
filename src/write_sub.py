"""Write the two submission files from an already scored pair table, with the decision rule of
WORK_DIR/decision.json (same writer as predict.py).

Usage: python write_sub.py <scored_file in WORK_DIR> <out_dir>
"""
import sys
from pathlib import Path

import polars as pl

from config import WORK_DIR
from io_utils import write_id_lists
from predict import apply_decision, id_lists, load_decision


def main(scored: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = pl.read_parquet(WORK_DIR / scored).select("r1", "r2", "p")
    dec = load_decision()
    sel = apply_decision(pairs, dec)
    ids = pl.read_parquet(WORK_DIR / "test_norm.parquet", columns=["entity_id", "src"]).with_row_index("rid")
    s1_ids = ids.filter(pl.col("src") == 1)["entity_id"].to_list()
    idmap = ids.select("rid", "entity_id")
    write_id_lists(out_dir / "matching_results.tsv", "matched_entity_ids", s1_ids, id_lists(sel, idmap))
    write_id_lists(out_dir / "candidate_pairs.tsv", "candidate_entity_ids", s1_ids, id_lists(pairs, idmap))
    print(f"decision {dec}: {sel.height:,} matches for {len(s1_ids):,} S1")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
