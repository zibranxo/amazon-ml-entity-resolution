"""Pairwise features for (S1 record, S2/S3 record) candidates.

All features are country-agnostic: they only look at normalised strings, token rarity
(IDF measured inside the record's own country) and retrieval context, so the model can be
applied to a country that is absent from the training data (France in the test set).
"""
import math
import time
from multiprocessing import Pool

import numpy as np
import polars as pl
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler

from blocking import FAMILIES
from config import N_JOBS

FIELDS = ["nm_full", "nm_core", "nm_sq", "nm_legal", "nm_web", "nm_alias", "nm_native", "nm_idtag",
          "ad_tok", "ad_comp", "ad_num", "ad_hn", "ad_empty", "ad_pobox", "ad_null"]
SOFT = 0.88  # Jaro-Winkler threshold for a fuzzy token match
IDF_CAP = 12.0  # IDF is capped so that "rare" means the same thing in large and small countries
# House-number offsets that the data generator applies to near-duplicate *distractor* records
# (records that copy an S1 entity but must not be matched to it). Found on the training data
# (each offset ~23k distractor pairs vs ~0.2k true pairs); the same spikes appear in every
# country of the test set, France included. 1 and 2 are left out: digit typos in true matches
# produce them as well.
DISTRACTOR_OFFSETS = (3, 4, 5, 7, 9, 11, 13, 21)

_IDF_N = None
_IDF_A = None
_ENR_X = None
_ENR_A = None


def build_idf(norm: pl.DataFrame) -> tuple:
    """Per-country IDF tables for name-core tokens and address tokens.

    Values are min(idf, IDF_CAP); tokens at the cap are left out of the tables (lookups default
    to IDF_CAP), which keeps the tables small enough to ship to every worker process."""
    idf_n, idf_a = {}, {}
    for c in norm["country"].unique().to_list():
        sub = norm.filter(pl.col("country") == c)
        n = sub.height
        for col, out in (("nm_core", idf_n), ("ad_tok", idf_a)):
            t = (sub.select(pl.int_range(pl.len()).alias("i"), pl.col(col).str.split(" ").alias("t"))
                    .explode("t").filter(pl.col("t") != "").unique(["i", "t"])
                    .group_by("t").agg(pl.len().alias("df")))
            v = np.log((n + 1) / (t["df"].to_numpy() + 0.5))
            keep = v < IDF_CAP
            out[c] = dict(zip(t["t"].filter(pl.Series(keep)).to_list(), v[keep].tolist()))
    return idf_n, idf_a


def _enr_tokens() -> pl.Expr:
    """Core name tokens plus legal designators (prefixed "L:") as one space-separated string."""
    legal = pl.col("nm_legal").str.split(" ").list.eval(
        pl.when(pl.element() != "").then(pl.lit("L:") + pl.element())).list.drop_nulls().list.join(" ")
    return pl.concat_str([pl.col("nm_core"), legal], separator=" ").str.strip_chars()


def token_enrichment(norm: pl.DataFrame, cand: pl.DataFrame, k: float = 5.0) -> tuple:
    """Unsupervised, per-country score of how strongly a name token that only ONE side of a pair
    has (x-only: in the S2/S3 name but not in the S1 name; a-only: the reverse) indicates a
    distractor.

    Uses the top-1 retrieved S1 of every S2/S3 record of the split itself (no labels): pairs whose
    house numbers differ by a distractor offset are almost all distractors, pairs with identical
    house numbers are mostly true matches. The score is the shrunk log-enrichment
        e(t) = log((n_off(t) + k*r) / (n_eq(t) + k)) - log(r),   r = N_off / N_eq
    so unseen/rare tokens score ~0. Computed the same way on train and on test, which lets it
    cover vocabularies (e.g. French) that never occur in the training labels. Tokens are the core
    name tokens plus the legal designators ("L:pvt", "L:public", ...)."""
    top = cand.filter(pl.col("rk2") == 1).select("r1", "r2")
    a = norm.select(pl.col("rid").alias("r1"), "country", _enr_tokens().alias("ca"), pl.col("ad_hn").alias("ha"))
    x = norm.select(pl.col("rid").alias("r2"), _enr_tokens().alias("cx"), pl.col("ad_hn").alias("hx"))
    d = top.join(a, on="r1").join(x, on="r2").filter((pl.col("ha") != "") & (pl.col("hx") != ""))
    diff = (pl.col("ha").cast(pl.Int64, strict=False) - pl.col("hx").cast(pl.Int64, strict=False)).abs()
    d = (d.with_columns(pl.when(pl.col("ha") == pl.col("hx")).then(pl.lit(0))
                          .when(diff.is_in(list(DISTRACTOR_OFFSETS))).then(pl.lit(1)).alias("off"))
          .filter(pl.col("off").is_not_null())
          .with_columns(pl.col("ca").str.split(" ").alias("ta"), pl.col("cx").str.split(" ").alias("tx")))
    tot = d.group_by("country").agg(pl.col("off").sum().alias("N1"), (1 - pl.col("off")).sum().alias("N0"))
    out = []
    for only in (pl.col("tx").list.set_difference("ta"), pl.col("ta").list.set_difference("tx")):
        e = (d.select("country", "off", only.alias("t")).explode("t", empty_as_null=True)
              .filter(pl.col("t").is_not_null() & (pl.col("t") != "")))
        g = (e.group_by("country", "t").agg(pl.col("off").sum().alias("n1"), (1 - pl.col("off")).sum().alias("n0"))
              .join(tot, on="country")
              .with_columns((pl.col("N1") / pl.col("N0")).alias("r"))
              .with_columns((((pl.col("n1") + k * pl.col("r")) / (pl.col("n0") + k)).log() - pl.col("r").log())
                            .alias("e"))
              .filter(pl.col("e").abs() > 0.05))
        out.append({c: dict(zip(sub["t"].to_list(), sub["e"].to_list()))
                    for c, sub in ((c, g.filter(pl.col("country") == c)) for c in g["country"].unique().to_list())})
    return out[0], out[1]


def _init(idf_n, idf_a, enr_x, enr_a):
    global _IDF_N, _IDF_A, _ENR_X, _ENR_A
    _IDF_N, _IDF_A, _ENR_X, _ENR_A = idf_n, idf_a, enr_x, enr_a


def _soft(ta, tx, idf, unk):
    """Soft-TF-IDF style alignment of two token lists.

    Returns (weighted overlap in [0,1], unmatched idf mass of a, of x, max unmatched idf a, x,
             monge-elkan a->x, x->a).
    """
    sa, sx = set(ta), set(tx)
    if not sa or not sx:
        wa = sum(idf.get(t, unk) for t in sa)
        wx = sum(idf.get(t, unk) for t in sx)
        return 0.0, wa, wx, max((idf.get(t, unk) for t in sa), default=0.0), \
            max((idf.get(t, unk) for t in sx), default=0.0), 0.0, 0.0
    matched_a, matched_x = set(), set()
    best_a = {}
    best_x = {}
    for a in sa:
        if a in sx:
            best_a[a] = 1.0
            matched_a.add(a)
    for x in sx:
        if x in sa:
            best_x[x] = 1.0
            matched_x.add(x)
    for a in sa - matched_a:
        b = 0.0
        for x in sx:
            s = JaroWinkler.similarity(a, x)
            if s > b:
                b = s
            if s > best_x.get(x, 0.0):
                best_x[x] = s
        best_a[a] = b
        if b >= SOFT:
            matched_a.add(a)
    for x in sx - matched_x:
        if x not in best_x:
            best_x[x] = max(JaroWinkler.similarity(a, x) for a in sa)
        if best_x[x] >= SOFT:
            matched_x.add(x)
    w = lambda t: idf.get(t, unk)
    wa_all = sum(w(t) for t in sa)
    wx_all = sum(w(t) for t in sx)
    wm = sum(w(t) * best_a[t] for t in matched_a) + sum(w(t) * best_x[t] for t in matched_x)
    overlap = wm / (wa_all + wx_all) if wa_all + wx_all > 0 else 0.0
    ua = [w(t) for t in sa - matched_a]
    ux = [w(t) for t in sx - matched_x]
    me_a = sum(best_a.values()) / len(sa)
    me_x = sum(best_x.values()) / len(sx)
    return overlap, sum(ua), sum(ux), max(ua, default=0.0), max(ux, default=0.0), me_a, me_x


def _num(s):
    try:
        return int(s)
    except ValueError:
        return None


_IX = {c: i for i, c in enumerate(FIELDS)}
NM_FULL, NM_CORE, NM_SQ, NM_LEGAL, NM_WEB, NM_ALIAS, NM_NATIVE, NM_IDTAG = (_IX[c] for c in FIELDS[:8])
AD_TOK, AD_COMP, AD_NUM, AD_HN, AD_EMPTY, AD_POBOX, AD_NULL = (_IX[c] for c in FIELDS[8:])


def pair_features(a, x, country):
    """a, x: tuples of normalised fields (order = FIELDS). Returns a list of floats (see NAMES)."""
    idf_n = _IDF_N.get(country, {})
    idf_a = _IDF_A.get(country, {})
    unk_n = IDF_CAP
    unk_a = IDF_CAP
    f = []
    # ---------------- names
    ca, cx = a[NM_CORE], x[NM_CORE]
    ta, tx = ca.split(), cx.split()
    ov, uwa, uwx, uma, umx, mea, mex = _soft(ta, tx, idf_n, unk_n)
    sa, sx = set(ta), set(tx)
    jac = len(sa & sx) / len(sa | sx) if sa | sx else 0.0
    f += [ov, uwa, uwx, uma, umx, mea, mex, jac, len(ta), len(tx), len(sa & sx)]
    f += [fuzz.ratio(ca, cx), fuzz.token_sort_ratio(ca, cx), fuzz.token_set_ratio(ca, cx),
          fuzz.partial_ratio(ca, cx) if ca and cx else 0.0]
    fa, fx = a[NM_FULL], x[NM_FULL]
    f += [fuzz.token_sort_ratio(fa, fx), fuzz.token_set_ratio(fa, fx)]
    qa, qx = a[NM_SQ], x[NM_SQ]
    f += [JaroWinkler.similarity(qa, qx), fuzz.ratio(qa, qx),
          fuzz.partial_ratio(qa, qx) if qa and qx else 0.0,
          float(bool(qx) and bool(qa) and (qx in qa or qa in qx)),
          float(qa == qx), len(qa), len(qx)]
    f += [float(ta[0] == tx[0]) if ta and tx else 0.0, float(ta[-1] == tx[-1]) if ta and tx else 0.0]
    la, lx = set(a[NM_LEGAL].split()), set(x[NM_LEGAL].split())
    f += [float(bool(la) and la == lx), float(bool(la) and bool(lx) and not (la & lx)),
          float(not lx), float(not la), len(la & lx)]
    f += [x[NM_WEB], x[NM_ALIAS], x[NM_NATIVE], x[NM_IDTAG]]
    enr_x = _ENR_X.get(country, {})
    enr_a = _ENR_A.get(country, {})
    ea_set = sa | {"L:" + t for t in la}
    ex_set = sx | {"L:" + t for t in lx}
    ex = [enr_x.get(t, 0.0) for t in ex_set - ea_set]
    ea = [enr_a.get(t, 0.0) for t in ea_set - ex_set]
    f += [max(ex, default=0.0), min(ex, default=0.0), sum(e > 1.0 for e in ex),
          max(ea, default=0.0), min(ea, default=0.0)]
    # ---------------- addresses
    aa, ax = a[AD_TOK], x[AD_TOK]
    x_empty = float(not ax)
    ta_al = [t for t in aa.split() if not t.isdigit()]
    tx_al = [t for t in ax.split() if not t.isdigit()]
    ov2, uwa2, uwx2, uma2, umx2, mea2, mex2 = _soft(ta_al, tx_al, idf_a, unk_a)
    s1, s2 = set(ta_al), set(tx_al)
    jac2 = len(s1 & s2) / len(s1 | s2) if s1 | s2 else 0.0
    f += [x_empty, ov2, uwa2, uwx2, uma2, umx2, mea2, mex2, jac2, len(ta_al), len(tx_al)]
    if aa and ax:
        f += [fuzz.token_set_ratio(aa, ax), fuzz.token_sort_ratio(aa, ax), fuzz.ratio(aa, ax)]
    else:
        f += [-1.0, -1.0, -1.0]
    na, nx = a[AD_NUM].split(), x[AD_NUM].split()
    sna, snx = set(na), set(nx)
    f += [len(sna & snx), len(sna - snx), len(snx - sna),
          len(sna & snx) / len(sna | snx) if sna | snx else -1.0]
    ha, hx = a[AD_HN], x[AD_HN]
    if ha and hx:
        ia, ix = _num(ha), _num(hx)
        rel = 0.0
        if ha != hx and (ha.startswith(hx) or hx.startswith(ha)):
            rel = 1.0
        diff = abs(ia - ix) / max(ia, ix, 1) if ia is not None and ix is not None else 1.0
        f += [float(ha == hx), rel, diff, float(hx in sna), float(ha in snx), 1.0]
    else:
        f += [0.0, 0.0, -1.0, float(bool(hx) and hx in sna), float(bool(ha) and ha in snx),
              0.0 if (ha or hx) else -1.0]
    ia = _num(ha) if ha else None
    ix = _num(hx) if hx else None
    vx = [v for v in (_num(t) for t in nx) if v is not None]
    va = [v for v in (_num(t) for t in na) if v is not None]
    f += [min(abs(ia - ix), 99999) if ia is not None and ix is not None else -1.0,
          min(min(abs(v - ia) for v in vx), 99999) if ia is not None and vx else -1.0,
          min(min(abs(v - ix) for v in va), 99999) if ix is not None and va else -1.0]
    comps_a = [c for c in a[AD_COMP].split("|") if c]
    comps_x = [c for c in x[AD_COMP].split("|") if c]
    if comps_a and comps_x:
        best = [max(fuzz.ratio(cx_, ca_) for ca_ in comps_a) for cx_ in comps_x]
        f += [sum(best) / len(best), min(best), sum(b >= 90 for b in best) / len(best), len(comps_x)]
    else:
        f += [-1.0, -1.0, -1.0, len(comps_x)]
    f += [x[AD_POBOX], x[AD_NULL], a[AD_POBOX]]
    return f


NAMES = (["n_ov", "n_unm_a", "n_unm_x", "n_unmax_a", "n_unmax_x", "n_me_a", "n_me_x", "n_jac",
          "n_len_a", "n_len_x", "n_inter",
          "n_ratio", "n_tsort", "n_tset", "n_partial", "nf_tsort", "nf_tset",
          "q_jw", "q_ratio", "q_partial", "q_contain", "q_eq", "q_len_a", "q_len_x",
          "n_first_eq", "n_last_eq",
          "l_same", "l_conflict", "l_x_none", "l_a_none", "l_inter",
          "x_web", "x_alias", "x_native", "x_idtag",
          "dx_max", "dx_min", "dx_cnt", "da_max", "da_min",
          "a_x_empty", "a_ov", "a_unm_a", "a_unm_x", "a_unmax_a", "a_unmax_x", "a_me_a", "a_me_x",
          "a_jac", "a_len_a", "a_len_x", "a_tset", "a_tsort", "a_ratio",
          "num_inter", "num_a_only", "num_x_only", "num_jac",
          "hn_eq", "hn_prefix", "hn_diff", "hn_x_in_a", "hn_a_in_x", "hn_both",
          "hn_absdiff", "hn_mind_ax", "hn_mind_xa",
          "c_mean", "c_min", "c_frac90", "c_nx",
          "x_pobox", "x_null", "a_pobox"])


def _work(chunk):
    a_rows, x_rows, countries = chunk
    return [pair_features(a, x, c) for a, x, c in zip(a_rows, x_rows, countries)]


def compute(pairs: pl.DataFrame, norm: pl.DataFrame, idf_n, idf_a, enr, block=300_000, chunk=6_000) -> pl.DataFrame:
    """pairs: r1, r2 (+ other columns, kept). norm: normalised records with row index 'rid'.
    enr: (x-only, a-only) token enrichment tables from token_enrichment().

    Work is split into blocks so that only one block of joined strings is held in memory.
    """
    t0 = time.time()
    A = norm.select(pl.col("rid").alias("r1"), pl.col("country").alias("a_country"),
                    *[pl.col(c).alias("a_" + c) for c in FIELDS])
    X = norm.select(pl.col("rid").alias("r2"), pl.col("src").alias("x_src"),
                    *[pl.col(c).alias("x_" + c) for c in FIELDS])
    outs = []
    with Pool(N_JOBS, initializer=_init, initargs=(idf_n, idf_a, enr[0], enr[1])) as pool:
        for s in range(0, pairs.height, block):
            p = pairs.slice(s, block)
            j = p.join(A, on="r1", how="left").join(X, on="r2", how="left")
            a_rows = j.select(["a_" + c for c in FIELDS]).rows()
            x_rows = j.select(["x_" + c for c in FIELDS]).rows()
            countries = j["a_country"].to_list()
            chunks = [(a_rows[i:i + chunk], x_rows[i:i + chunk], countries[i:i + chunk])
                      for i in range(0, len(a_rows), chunk)]
            feats = []
            for r in pool.imap(_work, chunks):
                feats.extend(r)
            arr = np.asarray(feats, dtype=np.float32)
            outs.append(j.select(p.columns + ["x_src"]).with_columns(
                [pl.Series(n, arr[:, i]) for i, n in enumerate(NAMES)]))
            del a_rows, x_rows, chunks, feats, j
            print(f"    features {min(s + block, pairs.height):,}/{pairs.height:,} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    return pl.concat(outs)


def add_number_edit_features(pairs: pl.DataFrame, norm: pl.DataFrame) -> pl.DataFrame:
    """House-number string edit distance (vectorised). Typos in true matches change one character
    (104 -> 103, 7951 -> 795, 91 -> 81) while distractor offsets mostly change two or more
    (3219 -> 3230, 344 -> 357)."""
    from rapidfuzz.distance import Levenshtein
    from rapidfuzz.process import cpdist
    h = norm.select("rid", "ad_hn")
    j = (pairs.select("r1", "r2")
              .join(h.rename({"rid": "r1", "ad_hn": "ha"}), on="r1", how="left", maintain_order="left")
              .join(h.rename({"rid": "r2", "ad_hn": "hx"}), on="r2", how="left", maintain_order="left"))
    ha, hx = j["ha"].fill_null(""), j["hx"].fill_null("")
    d = cpdist(ha.to_list(), hx.to_list(), scorer=Levenshtein.distance, workers=-1)
    both = ((ha != "") & (hx != "")).to_numpy()
    return pairs.with_columns(pl.Series("hn_lev", np.where(both, d.astype(np.float32), np.float32(-1))))


def context_features(cand: pl.DataFrame) -> pl.DataFrame:
    """Retrieval-context features computed on the full candidate table (vectorised)."""
    fam_bits = [(pl.col("fmask").cast(pl.Int32) & (1 << i) > 0).cast(pl.Int8).alias("k_" + f)
                for i, f in enumerate(FAMILIES)]
    c = cand.with_columns(fam_bits)
    c = c.with_columns(
        pl.col("score").max().over("r2").alias("r2_best"),
        pl.len().over("r2").alias("r2_n"),
        pl.len().over("r1").alias("r1_n"),
        pl.col("score").rank("ordinal", descending=True).over("r1").alias("rk1"),
        pl.col("score").max().over("r1").alias("r1_best"),
    )
    second = (c.filter(pl.col("rk2") == 2).select("r2", pl.col("score").alias("r2_second")))
    c = c.join(second, on="r2", how="left").with_columns(pl.col("r2_second").fill_null(0.0))
    c = c.with_columns(
        (pl.col("score") / pl.col("r2_best")).alias("s_rel2"),
        pl.when(pl.col("rk2") == 1).then(pl.col("score") - pl.col("r2_second"))
          .otherwise(pl.col("score") - pl.col("r2_best")).alias("s_margin2"),
        (pl.col("score") / pl.col("r1_best")).alias("s_rel1"),
    )
    return c


def ambiguity_features(norm: pl.DataFrame) -> pl.DataFrame:
    """Per-record counts of S1 records sharing the same full name / identical address."""
    F = pl.col("nm_core").str.split(" ").list.sort().list.join(" ")
    base = norm.select("rid", "src", "country", F.alias("F"), "ad_tok")
    s1 = base.filter(pl.col("src") == 1)
    fcnt = s1.group_by("country", "F").agg(pl.len().alias("amb_name"))
    acnt = s1.filter(pl.col("ad_tok") != "").group_by("country", "ad_tok").agg(pl.len().alias("amb_addr"))
    fx = base.group_by("country", "F").agg(pl.len().alias("amb_name_all"))
    out = (base.join(fcnt, on=["country", "F"], how="left")
               .join(acnt, on=["country", "ad_tok"], how="left")
               .join(fx, on=["country", "F"], how="left")
               .select("rid", pl.col("amb_name").fill_null(0), pl.col("amb_addr").fill_null(0),
                       pl.col("amb_name_all").fill_null(0)))
    return out
