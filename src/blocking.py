"""Candidate generation (blocking) as capped inverted-index retrieval.

Each record is described by a set of hashed composite *keys* built from its name channel
(full core name, leave-one-out subsets, wildcard-initial variants, token pairs, squashed
forms) and its address channel (numbers, address tokens), plus cross-channel keys
(name x number, name x address token, number x address token).

Retrieval runs in the REVERSE direction: every S2/S3 record belongs to at most one S1
entity, so each S2/S3 record retrieves its top-k S1 records by an IDF-weighted sum over
shared keys. S1 posting lists longer than a per-family cap are ignored (stop-key pruning),
which bounds the work per query. The S1-side candidate list is the union of the S2/S3
records that retrieved it. Everything runs inside one country (country labels are exact).
"""
import time

import polars as pl

# family -> (cap on S1 posting-list length, weight multiplier)
FAMILIES = {
    "TF": (100, 1.2),   # full sorted core name, and leave-one-out subsets of it
    "TW": (40, 0.8),    # full name with one token replaced by its initial (typo tolerance)
    "T1": (5, 1.0),     # single rare name token
    "T2": (40, 1.0),    # unordered pair of name tokens
    "SQ": (40, 1.0),    # squashed core / first-2 / first-3 tokens / 8-char prefix
    "FN": (40, 1.0),    # full name x number
    "FA": (40, 1.0),    # full name x address token
    "TA": (40, 1.0),    # rare name token x address token
    "TN": (40, 1.0),    # rare name token x number
    "NA": (40, 0.8),    # number x address token
    "AA": (25, 0.8),    # pair of rare address tokens
    "IN": (40, 1.0),    # name initialism (S1) / single short name token (S2/S3) x number or address token
}
ADDRESS_FAMILIES = ("NA", "AA")  # families used by the address-only ranking channel
FAM_ID = {f: i for i, f in enumerate(FAMILIES)}
MAX_T = 6       # name tokens used
MAX_A = 20      # address tokens used
MAX_N = 4       # numbers used
DF_MAX_FRAC = 0.15  # address tokens more frequent than this are never used in keys


def _hash(expr, fam):
    return pl.concat_str([pl.lit(fam), expr], separator="#").hash(7)


def _sorted_pair(a, b):
    return pl.when(a < b).then(pl.concat_str([a, b], separator="|")) \
             .otherwise(pl.concat_str([b, a], separator="|"))


def prepare_tokens(df: pl.DataFrame) -> pl.DataFrame:
    """Per record token lists (rarity measured within the frame, i.e. within one country)."""
    n = df.height
    tn = (df.select("rid", pl.col("nm_core").str.split(" ").alias("t")).explode("t")
            .filter(pl.col("t").is_not_null() & (pl.col("t") != "")).unique(["rid", "t"]))
    dft = tn.group_by("t").agg(pl.len().cast(pl.UInt32).alias("df"))
    tn = tn.join(dft, on="t").sort(["rid", "df", "t"])
    tl = tn.group_by("rid", maintain_order=True).agg(
        pl.col("t").head(MAX_T).alias("T"), pl.col("t").head(3).alias("T3"),
        pl.col("t").sort().str.join(" ").alias("F"), pl.len().cast(pl.UInt8).alias("nt"))
    # initialism of the core name in its original token order (S1: "north engineering" -> "ne");
    # a single short alphabetic core token is its own initialism key (S2/S3: "NE")
    words = pl.col("nm_core").str.split(" ")
    ini = (pl.when((words.list.len() >= 2) & (words.list.len() <= 6))
             .then(words.list.eval(pl.element().str.slice(0, 1)).list.join(""))
             .when(pl.col("nm_core").str.contains(r"^[a-z]{2,6}$")).then(pl.col("nm_core")))
    del tn, dft
    ta = (df.select("rid", pl.col("ad_tok").str.split(" ").alias("a")).explode("a")
            .filter(pl.col("a").is_not_null() & (pl.col("a").str.len_chars() >= 3)
                    & ~pl.col("a").str.contains(r"^\d+$")).unique(["rid", "a"]))
    dfa = ta.group_by("a").agg(pl.len().cast(pl.UInt32).alias("df"))
    ta = ta.join(dfa, on="a").filter(pl.col("df") <= max(50, int(DF_MAX_FRAC * n))) \
           .sort(["rid", "df", "a"])
    al = ta.group_by("rid", maintain_order=True).agg(
        pl.col("a").head(MAX_A).alias("A"), pl.col("a").head(4).alias("A4"))
    del ta, dfa
    base = df.select("rid", "src", "nm_sq", "nm_core", ini.alias("I"),
                     pl.col("ad_num").str.split(" ").list.eval(pl.element().filter(pl.element() != ""))
                       .list.unique(maintain_order=True).list.head(MAX_N).alias("N"))
    return base.join(tl, on="rid", how="left").join(al, on="rid", how="left")


def make_keys(tok: pl.DataFrame) -> pl.DataFrame:
    """(rid, fam, key) for a chunk of prepared records."""
    out = []

    def emit(frame, fam, expr):
        out.append(frame.select("rid", pl.lit(FAM_ID[fam], dtype=pl.UInt8).alias("fam"),
                                _hash(expr, fam).alias("key"), expr.is_not_null().alias("_ok"))
                        .filter(pl.col("_ok")).drop("_ok"))

    T = pl.col("T")
    F = pl.col("F")
    # full name + leave-one-out / wildcard variants (built with a per-record token self-join)
    emit(tok, "TF", F)
    et = (tok.filter((pl.col("nt") >= 2) & (pl.col("nt") <= 6))
             .select("rid", "nt", pl.col("F").str.split(" ").alias("t"))
             .with_columns(pl.int_ranges(pl.col("t").list.len()).alias("i"))
             .explode("t", "i"))
    sj = et.join(et.select("rid", pl.col("t").alias("u"), pl.col("i").alias("j")), on="rid")
    loo = (sj.filter((pl.col("nt") >= 3) & (pl.col("i") != pl.col("j")))
             .group_by("rid", "i").agg(pl.col("u").sort().str.join(" ").alias("v")))
    emit(loo, "TF", pl.col("v"))
    wild = (sj.filter(pl.col("nt") <= 4)
              .with_columns(pl.when(pl.col("i") == pl.col("j"))
                              .then(pl.col("u").str.slice(0, 1) + pl.lit("*")).otherwise(pl.col("u")).alias("u"))
              .group_by("rid", "i").agg(pl.col("u").sort().str.join(" ").alias("v")))
    emit(wild, "TW", pl.col("v"))
    del et, sj, loo, wild
    emit(tok.select("rid", T.alias("t")).explode("t").filter(pl.col("t").is_not_null()), "T1", pl.col("t"))
    for i in range(MAX_T):
        for j in range(i + 1, MAX_T):
            emit(tok, "T2", _sorted_pair(T.list.get(i, null_on_oob=True), T.list.get(j, null_on_oob=True)))
    # squashed variants
    sq = pl.col("nm_sq")
    emit(tok, "SQ", pl.when(sq.str.len_chars() >= 5).then(sq))
    emit(tok, "SQ", pl.when(sq.str.len_chars() >= 9).then(pl.lit("p:") + sq.str.slice(0, 8)))
    words = pl.col("nm_core").str.split(" ")
    two = words.list.head(2).list.join("")
    three = words.list.head(3).list.join("")
    emit(tok, "SQ", pl.when(two.str.len_chars() >= 6).then(two))
    emit(tok, "SQ", pl.when(three.str.len_chars() >= 8).then(three))
    # address-channel and cross keys
    ea = tok.select("rid", "T3", "F", "N", pl.col("A").alias("a")).explode("a").filter(pl.col("a").is_not_null())
    emit(ea, "FA", pl.concat_str([F, pl.col("a")], separator="|"))
    for i in range(3):
        emit(ea, "TA", pl.concat_str([pl.col("T3").list.get(i, null_on_oob=True), pl.col("a")], separator="|"))
    en = tok.select("rid", "T3", "F", "A", pl.col("N").alias("n")).explode("n").filter(pl.col("n").is_not_null())
    emit(en, "FN", pl.concat_str([F, pl.col("n")], separator="|"))
    for i in range(3):
        emit(en, "TN", pl.concat_str([pl.col("T3").list.get(i, null_on_oob=True), pl.col("n")], separator="|"))
    ena = en.select("rid", "n", pl.col("A").alias("a")).explode("a").filter(pl.col("a").is_not_null())
    emit(ena, "NA", pl.concat_str([pl.col("n"), pl.col("a")], separator="|"))
    ei = tok.select("rid", "I", "N", "A4").filter(pl.col("I").is_not_null())
    ein = ei.select("rid", "I", pl.col("N").alias("n")).explode("n").filter(pl.col("n").is_not_null())
    emit(ein, "IN", pl.concat_str([pl.col("I"), pl.col("n")], separator="|"))
    eia = ei.select("rid", "I", pl.col("A4").alias("a")).explode("a").filter(pl.col("a").is_not_null())
    emit(eia, "IN", pl.concat_str([pl.col("I"), pl.col("a")], separator="|"))
    A4 = pl.col("A4")
    for i in range(4):
        for j in range(i + 1, 4):
            emit(tok, "AA", _sorted_pair(A4.list.get(i, null_on_oob=True), A4.list.get(j, null_on_oob=True)))
    return pl.concat(out).unique(["rid", "key"])


def build_index(tok1: pl.DataFrame, chunk=300_000) -> pl.DataFrame:
    """S1 inverted index restricted to admissible keys: (key, r1, w)."""
    k = pl.concat([make_keys(tok1.slice(i, chunk)) for i in range(0, tok1.height, chunk)])
    n1 = tok1.height
    caps = pl.DataFrame({"fam": list(FAM_ID.values()),
                         "cap": [FAMILIES[f][0] for f in FAMILIES],
                         "fw": [FAMILIES[f][1] for f in FAMILIES]},
                        schema={"fam": pl.UInt8, "cap": pl.UInt32, "fw": pl.Float32})
    cnt = (k.group_by("key").agg(pl.len().cast(pl.UInt32).alias("n1"), pl.col("fam").first())
             .join(caps, on="fam").filter(pl.col("n1") <= pl.col("cap"))
             .with_columns((pl.col("fw") * (1.0 + n1 / pl.col("n1").cast(pl.Float32)).log(2))
                           .cast(pl.Float32).alias("w")))
    return k.join(cnt.select("key", "w"), on="key").select(
        "key", pl.col("rid").alias("r1"), "w",
        pl.lit(2, dtype=pl.UInt16).pow(pl.col("fam")).cast(pl.UInt16).alias("fbit"))


def retrieve(index: pl.DataFrame, tok2: pl.DataFrame, k: int, ka: int = 0, chunk=100_000, verbose=True):
    """Reverse retrieval: for each S2/S3 record, its top-k S1 records by total score, plus (ka>0)
    its top-ka S1 records by the score of the address-only families."""
    abits = sum(2 ** FAM_ID[f] for f in ADDRESS_FAMILIES)
    t0 = time.time()
    res = []
    for s in range(0, tok2.height, chunk):
        q = make_keys(tok2.slice(s, chunk))
        p = (q.drop("fam").join(index, on="key")
               .group_by(pl.col("rid").alias("r2"), "r1")
               .agg(pl.col("w").sum().alias("score"), pl.len().cast(pl.UInt16).alias("nk"),
                    pl.col("fbit").bitwise_or().alias("fmask"),
                    pl.col("w").filter((pl.col("fbit") & abits) > 0).sum().alias("score_a")))
        p = p.with_columns(pl.col("score").rank("ordinal", descending=True).over("r2")
                           .cast(pl.UInt16).alias("rk2"),
                           pl.when(pl.col("score_a") > 0)
                             .then(pl.col("score_a").rank("ordinal", descending=True).over("r2"))
                             .otherwise(9999).cast(pl.UInt16).alias("rk_a"))
        p = p.filter((pl.col("rk2") <= k) | (pl.col("rk_a") <= ka))
        res.append(p)
        if verbose and (s // chunk) % 10 == 0:
            print(f"    {min(s + chunk, tok2.height):,}/{tok2.height:,} queries  {time.time() - t0:.0f}s", flush=True)
    return pl.concat(res)


def run_country(df: pl.DataFrame, k: int, ka: int = 0, verbose=True) -> pl.DataFrame:
    """df: normalised records of one country with a global ``rid``. Returns reverse top-k pairs."""
    t0 = time.time()
    tok = prepare_tokens(df)
    tok1 = tok.filter(pl.col("src") == 1)
    tok2 = tok.filter(pl.col("src") != 1)
    del tok
    if verbose:
        print(f"  tokens ready {time.time() - t0:.0f}s (S1 {tok1.height:,}, S2/S3 {tok2.height:,})", flush=True)
    index = build_index(tok1)
    if verbose:
        print(f"  index {index.height:,} postings {time.time() - t0:.0f}s", flush=True)
    return retrieve(index, tok2, k, ka, verbose=verbose)
