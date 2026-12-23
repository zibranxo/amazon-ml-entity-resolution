"""Transductive extension of the address-component alias map on an UNLABELLED split (test).

learn_dicts.py learns component aliases (state names <-> codes, native-script states, city
aliases) from TRUE training pairs. A country that has no training labels (France in the test set)
gets no aliases, although its sources systematically alternate e.g. the region and the
department of an address ("Hauts-de-France" / "Nord" / "Pas-de-Calais", "Pays de la Loire" /
"Loire-Atlantique", "Nouvelle-Aquitaine" / "Gironde").

Here the same Dice-filtered co-occurrence statistic is computed on the split's own high-confidence
matches (first-stage probability >= MIN_P and best candidate of the S2/S3 record), which are
almost surely true matches or near-duplicate copies of the same entity; either way their address
components differ only by source noise. New aliases are written to
WORK_DIR/<split>_comp_map_extra.json and used by prepare.py (entries of the training map win).

Usage: python induce_comp_map.py test [scored_pairs_file]
"""
import collections
import json
import sys

import polars as pl

from config import WORK_DIR
from io_utils import read_all
from textnorm import raw_addr_components

MIN_P = 0.99


def main(split: str, scored="test_scored.parquet"):
    base = json.load(open(WORK_DIR / "dicts.json", encoding="utf-8"))["comp_map"]
    s = pl.read_parquet(WORK_DIR / scored)
    s = s.filter((pl.col("p") >= MIN_P) & (pl.col("p") == pl.col("p").max().over("r2")))
    raw = read_all(split).with_row_index("rid").select("rid", "business_address")
    j = (s.select("r1", "r2")
          .join(raw.rename({"rid": "r1", "business_address": "a1"}), on="r1")
          .join(raw.rename({"rid": "r2", "business_address": "a2"}), on="r2"))
    pair_cnt, only_a, only_b, both = (collections.Counter() for _ in range(4))
    for a1, a2 in zip(j["a1"].to_list(), j["a2"].to_list()):
        A = {c for c in raw_addr_components(a1) if not any(ch.isdigit() for ch in c)}
        B = {c for c in raw_addr_components(a2) if not any(ch.isdigit() for ch in c)}
        for c in A & B:
            both[c] += 1
        oa, ob = A - B, B - A
        for a in oa:
            only_a[a] += 1
        for b in ob:
            only_b[b] += 1
            for a in oa:
                pair_cnt[(b, a)] += 1
    best = {}
    for (b, a), n in pair_cnt.items():
        dice = n / (only_b[b] * only_a[a]) ** 0.5
        if dice > best.get(b, (None, 0, 0.0))[2]:
            best[b] = (a, n, dice)
    extra = {}
    for b, (a, n, dice) in best.items():
        if b in base or n < 25 or dice < 0.15 or n / only_b[b] < 0.5 or n <= 2 * both[b]:
            continue
        extra[b] = base.get(a, a)
    for k in list(extra):  # resolve chains inside the new entries
        seen, v = {k}, extra[k]
        while v in extra and v not in seen:
            seen.add(v)
            v = extra[v]
        extra[k] = v
    extra = {k: v for k, v in extra.items() if k != v}
    json.dump(extra, open(WORK_DIR / f"{split}_comp_map_extra.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[{split}] {j.height:,} high-confidence pairs; {len(extra)} new component aliases")
    top = sorted(extra.items(), key=lambda kv: -pair_cnt[(kv[0], kv[1])])[:40]
    print(top)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "test_scored.parquet")
