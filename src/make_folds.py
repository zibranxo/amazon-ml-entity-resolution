"""Record-disjoint folds: assign whole connected components of the candidate graph to folds.

The S1-id split (learn_dicts.py) lets the S1 entities that compete for one S2/S3 record fall in
different folds, so a cross-fitted model may have been trained on a competitor pair of the same
record (and on the record's label) when it predicts the out-of-fold pair. Here S1 entities are
linked through every S2/S3 record they share among the prefiltered candidate pairs that matter
for the second stage: the record's top-1 candidate, the true pairs (all copies of an entity travel
together) and every pair whose first-stage OOF probability is >= MIN_P. Linking all candidates
(rk2 <= 2 already) chains generic names into one giant component per country, so the edge set is
restricted to competitors the models can actually confuse. Each connected component is placed in
one fold (largest first, into the currently smallest fold).

Usage:
  python make_folds.py stats              -> component size distribution for several MIN_P
  python make_folds.py write <min_p> <out_dir>
        -> <out_dir>/split.parquet and <out_dir>/train_pairs_f{0..4}.parquet regrouped by the
           new folds (pair features do not depend on the fold, so no rebuild is needed)
"""
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from config import SEED, WORK_DIR

N_FOLDS = 5


def load_edges():
    """Candidate pairs with rk2, label and first-stage OOF probability (oof_f*.parquet)."""
    pairs = pl.concat([pl.read_parquet(WORK_DIR / f"train_pairs_f{f}.parquet", columns=["r1", "r2", "rk2", "y"])
                       for f in range(N_FOLDS)])
    p = pl.concat([pl.read_parquet(WORK_DIR / f"oof_f{f}.parquet", columns=["r1", "r2", "p"]) for f in range(N_FOLDS)])
    return pairs.join(p, on=["r1", "r2"], how="left").with_columns(pl.col("p").fill_null(0.0))


def components(edges: pl.DataFrame, min_p: float, n_nodes: int):
    e = edges.filter((pl.col("rk2") == 1) | (pl.col("y") == 1) | (pl.col("p") >= min_p))
    r1 = e["r1"].to_numpy().astype(np.int64)
    r2 = e["r2"].to_numpy().astype(np.int64)
    g = coo_matrix((np.ones(len(r1), dtype=np.int8), (r1, r2)), shape=(n_nodes, n_nodes))
    _, lab = connected_components(g, directed=False)
    return lab


def s1_components(min_p, edges, s1_rids, n_nodes):
    lab = components(edges, min_p, n_nodes)
    comp = lab[s1_rids]
    _, inv, cnt = np.unique(comp, return_inverse=True, return_counts=True)
    return inv, cnt


def stats():
    t0 = time.time()
    norm = pl.read_parquet(WORK_DIR / "train_norm.parquet", columns=["src"]).with_row_index("rid")
    s1_rids = norm.filter(pl.col("src") == 1)["rid"].to_numpy()
    edges = load_edges()
    print(f"{edges.height:,} pairs, {len(s1_rids):,} S1 ({time.time() - t0:.0f}s)", flush=True)
    for min_p in (0.5, 0.2, 0.1, 0.05, 0.02, 0.01):
        inv, cnt = s1_components(min_p, edges, s1_rids, norm.height)
        size = cnt[inv]
        print(f"p>={min_p}: {len(cnt):,} components; largest {np.sort(cnt)[-5:][::-1].tolist()}; "
              f"S1 in comps >=100: {(size >= 100).mean():.2%}, >=1000: {(size >= 1000).mean():.2%}, "
              f"largest share {cnt.max() / len(s1_rids):.2%} ({time.time() - t0:.0f}s)", flush=True)


def write(min_p: float, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    norm = pl.read_parquet(WORK_DIR / "train_norm.parquet", columns=["entity_id", "src"]).with_row_index("rid")
    s1 = norm.filter(pl.col("src") == 1)
    s1_rids = s1["rid"].to_numpy()
    edges = load_edges()
    inv, cnt = s1_components(min_p, edges, s1_rids, norm.height)
    assert cnt.max() < 0.1 * len(s1_rids), f"giant component ({cnt.max():,} S1): use a larger min_p"
    # largest components first, each into the currently smallest fold; ties broken randomly
    rng = np.random.default_rng(SEED)
    order = np.lexsort((rng.random(len(cnt)), -cnt))
    load = np.zeros(N_FOLDS, dtype=np.int64)
    comp_fold = np.empty(len(cnt), dtype=np.int8)
    for c in order:
        f = int(np.argmin(load))
        comp_fold[c] = f
        load[f] += cnt[c]
    fold = comp_fold[inv]
    print(f"p>={min_p}: {len(cnt):,} components, fold sizes {load.tolist()}", flush=True)
    split = pl.DataFrame({"s1": s1["entity_id"], "fold": fold})
    split.write_parquet(out_dir / "split.parquet")
    fmap = pl.DataFrame({"r1": s1_rids.astype(np.uint32), "fold_new": fold})
    old = pl.concat([pl.scan_parquet(WORK_DIR / f"train_pairs_f{f}.parquet") for f in range(N_FOLDS)])
    r1_dtype = pl.read_parquet(WORK_DIR / "train_pairs_f0.parquet", n_rows=1)["r1"].dtype
    fmap = fmap.with_columns(pl.col("r1").cast(r1_dtype))
    for f in range(N_FOLDS):
        part = (old.join(fmap.lazy(), on="r1").filter(pl.col("fold_new") == f).drop("fold_new").collect())
        part.write_parquet(out_dir / f"train_pairs_f{f}.parquet")
        print(f"  fold {f}: {part.height:,} pairs", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "stats":
        stats()
    elif sys.argv[1] == "write":
        write(float(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
