"""Learn lookup tables from the TRAIN ground truth only (no external data).

Outputs (WORK_DIR/dicts.json):
  translit   native-script token -> Latin canonical token, learned by position-aligning
             native-script S2/S3 names with the Latin name of their true S1 match.
  comp_map   address component -> canonical component (state codes/names, native-script
             state names, city aliases), learned from components that systematically
             replace each other in true pairs.
Also writes WORK_DIR/split.parquet: a fixed 5-fold split of train S1 ids (fold 0 = validation).
"""
import collections
import json
import time

import numpy as np
import polars as pl

from config import SEED, WORK_DIR
from io_utils import read_gt_ids, read_gt_pairs, read_source
from textnorm import _INDIC, native_tokens, norm_name, raw_addr_components


def main():
    t0 = time.time()
    ids = read_gt_ids()
    rng = np.random.default_rng(SEED)
    folds = rng.integers(0, 5, len(ids))
    pl.DataFrame({"s1": ids, "fold": folds.astype(np.int8)}).write_parquet(WORK_DIR / "split.parquet")

    s1 = read_source("train", 1).select(pl.col("entity_id").alias("s1"),
                                        pl.col("business_name").alias("n1"),
                                        pl.col("business_address").alias("a1"))
    s23 = pl.concat([read_source("train", 2), read_source("train", 3)]).select(
        pl.col("entity_id").alias("m"), pl.col("business_name").alias("n2"),
        pl.col("business_address").alias("a2"))
    p = read_gt_pairs().join(s1, on="s1").join(s23, on="m")
    print("pairs", p.height, f"{time.time() - t0:.1f}s")

    # ---------------------------------------------------------------- transliteration
    nat = p.filter(pl.col("n2").str.contains(r"[ऀ-෿]"))
    cnt = collections.defaultdict(collections.Counter)
    used = 0
    for n1, n2 in zip(nat["n1"].to_list(), nat["n2"].to_list()):
        lat = norm_name(n1)["nm_full"].split()
        nt = native_tokens(n2)
        if len(lat) != len(nt):
            continue
        used += 1
        for a, b in zip(nt, lat):
            if _INDIC.search(a):
                cnt[a][b] += 1
    translit = {}
    for a, c in cnt.items():
        b, n = c.most_common(1)[0]
        if n >= 2 and n / sum(c.values()) >= 0.5:
            translit[a] = b
    print(f"translit: {len(translit)} tokens from {used}/{nat.height} aligned pairs")

    # ---------------------------------------------------------------- address components
    samp = p.sample(n=min(2_500_000, p.height), seed=SEED)
    pair_cnt = collections.Counter()
    only_a = collections.Counter()
    only_b = collections.Counter()
    both = collections.Counter()
    for a1, a2 in zip(samp["a1"].to_list(), samp["a2"].to_list()):
        A = {c for c in raw_addr_components(a1) if not any(ch.isdigit() for ch in c)}
        B = {c for c in raw_addr_components(a2) if not any(ch.isdigit() for ch in c)}
        for c in A & B:
            both[c] += 1
        ob = B - A
        oa = A - B
        for a in oa:
            only_a[a] += 1
        for b in ob:
            only_b[b] += 1
            for a in oa:
                pair_cnt[(b, a)] += 1
    best = {}
    for (b, a), n in pair_cnt.items():
        # Dice association: a frequent component (e.g. a state name) co-occurs with
        # everything, so raw counts alone produce spurious locality -> state maps.
        dice = n / (only_b[b] * only_a[a]) ** 0.5
        if dice > best.get(b, (None, 0, 0.0))[2]:
            best[b] = (a, n, dice)
    comp_map = {}
    for b, (a, n, dice) in best.items():
        if n >= 25 and dice >= 0.15 and n / only_b[b] >= 0.5 and n > 2 * both[b]:
            comp_map[b] = a
    # resolve chains a->b->c
    for k in list(comp_map):
        seen = {k}
        v = comp_map[k]
        while v in comp_map and v not in seen:
            seen.add(v)
            v = comp_map[v]
        comp_map[k] = v
    comp_map = {k: v for k, v in comp_map.items() if k != v}
    print(f"comp_map: {len(comp_map)} entries")
    json.dump({"translit": translit, "comp_map": comp_map},
              open(WORK_DIR / "dicts.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"done {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
