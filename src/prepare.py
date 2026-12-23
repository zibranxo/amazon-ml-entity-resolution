"""Normalise every record of a split (all three sources) and cache it as parquet.

Usage: python prepare.py train|test [extra_comp_map_json]
  extra_comp_map_json: address-component aliases induced on the split itself (induce_comp_map.py);
                       entries of the training map (dicts.json) take precedence.
Output: WORK_DIR/<split>_norm.parquet
"""
import json
import sys
import time
from multiprocessing import Pool

import polars as pl

from config import N_JOBS, WORK_DIR
from io_utils import read_all
from textnorm import norm_addr, norm_name

NAME_COLS = ["nm_full", "nm_core", "nm_sq", "nm_legal", "nm_alt", "nm_web", "nm_alias",
             "nm_native", "nm_idtag"]
ADDR_COLS = ["ad_tok", "ad_comp", "ad_num", "ad_hn", "ad_empty", "ad_pobox", "ad_null"]
_T = None
_C = None


def _init(dict_path, extra_comp_path):
    global _T, _C
    d = json.load(open(dict_path, encoding="utf-8"))
    _T = d["translit"]
    _C = d["comp_map"]
    if extra_comp_path:
        extra = json.load(open(extra_comp_path, encoding="utf-8"))
        for k, v in extra.items():
            _C.setdefault(k, v)


def _work(chunk):
    names, addrs = chunk
    out = {c: [] for c in NAME_COLS + ADDR_COLS}
    for n, a in zip(names, addrs):
        r = norm_name(n, _T)
        for c in NAME_COLS:
            out[c].append(r[c])
        r = norm_addr(a, _C)
        for c in ADDR_COLS:
            out[c].append(r[c])
    return out


def normalise(df: pl.DataFrame, extra_comp_path=None, chunk=40_000) -> pl.DataFrame:
    names = df["business_name"].to_list()
    addrs = df["business_address"].to_list()
    chunks = [(names[i:i + chunk], addrs[i:i + chunk]) for i in range(0, len(names), chunk)]
    cols = {c: [] for c in NAME_COLS + ADDR_COLS}
    with Pool(N_JOBS, initializer=_init,
              initargs=(str(WORK_DIR / "dicts.json"), extra_comp_path)) as pool:
        for res in pool.imap(_work, chunks, chunksize=1):
            for c in cols:
                cols[c].extend(res[c])
    int_cols = {"nm_web", "nm_alias", "nm_native", "nm_idtag", "ad_empty", "ad_pobox", "ad_null"}
    return df.with_columns([
        pl.Series(c, v, dtype=pl.Int8 if c in int_cols else pl.Utf8) for c, v in cols.items()])


_V = None


def _init_seg(vocab):
    global _V
    _V = vocab


def _seg_work(sqs):
    from segment import segmented_core
    return [segmented_core(s, _V) for s in sqs]


def segment_web_names(df: pl.DataFrame, chunk=20_000) -> pl.DataFrame:
    """Replace the single squashed token of website/handle names by its word segmentation."""
    from segment import build_vocab
    from textnorm import LEGAL
    vocab = build_vocab(df.filter(pl.col("nm_web") == 0)["nm_full"].to_list())
    for raw, canon in LEGAL.items():
        if raw not in vocab and canon in vocab:
            vocab[raw] = vocab[canon] + 0.5
    web = df.filter(pl.col("nm_web") == 1).select("entity_id", "nm_sq")
    sqs = web["nm_sq"].to_list()
    chunks = [sqs[i:i + chunk] for i in range(0, len(sqs), chunk)]
    res = []
    with Pool(N_JOBS, initializer=_init_seg, initargs=(vocab,)) as pool:
        for r in pool.imap(_seg_work, chunks):
            res.extend(r)
    seg = web.select("entity_id").with_columns(
        pl.Series("seg_core", [r[0] for r in res], dtype=pl.Utf8),
        pl.Series("seg_full", [r[1] for r in res], dtype=pl.Utf8))
    df = df.join(seg, on="entity_id", how="left")
    return df.with_columns(
        pl.coalesce("seg_core", "nm_core").alias("nm_core"),
        pl.coalesce("seg_full", "nm_full").alias("nm_full")).drop("seg_core", "seg_full")


def main(split: str, extra_comp_path=None):
    t0 = time.time()
    df = read_all(split)
    print(f"{split}: {df.height} records read in {time.time() - t0:.1f}s")
    df = normalise(df, extra_comp_path)
    print(f"{split}: normalised in {time.time() - t0:.1f}s")
    df = segment_web_names(df)
    df.write_parquet(WORK_DIR / f"{split}_norm.parquet")
    print(f"{split}: web names segmented, saved in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
