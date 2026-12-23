"""Turning pair probabilities into per-S1 match sets, and macro F0.5 evaluation.

Decision rule (see Waegeman et al., JMLR 2014; Jansche 2007; Ye et al. 2012):
  1. Exclusivity: an S2/S3 record belongs to at most one S1 entity, so only its most probable
     S1 candidate may keep it (best-match assignment).
  2. Per S1 entity, pick the prediction set maximising the *expected* F0.5 under the
     calibrated probabilities. Under independence the optimal set is a top-k prefix of the
     candidates sorted by probability; predicting nothing has expected score P(no true match).
"""
import numpy as np
import polars as pl
from numba import njit

BETA2 = 0.25


@njit(cache=True)
def _pb(p):
    """Poisson-binomial pmf of the number of successes."""
    n = p.shape[0]
    d = np.zeros(n + 1)
    d[0] = 1.0
    for i in range(n):
        for j in range(i + 1, 0, -1):
            d[j] = d[j] * (1.0 - p[i]) + d[j - 1] * p[i]
        d[0] = d[0] * (1.0 - p[i])
    return d


@njit(cache=True)
def _best_k(p, empty_bias, extra_true):
    """p sorted descending. Returns (k*, E[F] at k*). extra_true: expected #true matches that
    are not among the candidates (blocking misses); modelled as a fixed count added to T."""
    n = p.shape[0]
    # suffix distributions of the number of true matches among p[k:]
    suf = np.zeros((n + 1, n + 1))
    suf[n, 0] = 1.0
    for k in range(n - 1, -1, -1):
        for j in range(0, n - k + 1):
            v = suf[k + 1, j] * (1.0 - p[k])
            if j > 0:
                v += suf[k + 1, j - 1] * p[k]
            suf[k, j] = v
    best_k = 0
    best_e = suf[0, 0] + empty_bias  # predict nothing: correct only if no true match at all
    pre = np.zeros(n + 1)
    pre[0] = 1.0
    for k in range(1, n + 1):
        q = p[k - 1]
        for j in range(k, 0, -1):
            pre[j] = pre[j] * (1.0 - q) + pre[j - 1] * q
        pre[0] = pre[0] * (1.0 - q)
        e = 0.0
        for a in range(1, k + 1):
            if pre[a] < 1e-12:
                continue
            s = 0.0
            for b in range(0, n - k + 1):
                if suf[k, b] < 1e-12:
                    continue
                s += suf[k, b] * (1.0 + BETA2) * a / (BETA2 * (a + b + extra_true) + k)
            e += pre[a] * s
        if e > best_e:
            best_e = e
            best_k = k
    return best_k, best_e


@njit(cache=True)
def _select(offsets, probs, empty_bias, extra_true, max_n):
    """probs are grouped per S1 (contiguous, each group sorted descending)."""
    keep = np.zeros(probs.shape[0], dtype=np.bool_)
    ev = np.zeros(offsets.shape[0] - 1)
    for g in range(offsets.shape[0] - 1):
        s, e = offsets[g], offsets[g + 1]
        m = min(e - s, max_n)
        if m == 0:
            ev[g] = 1.0
            continue
        k, v = _best_k(probs[s:s + m], empty_bias, extra_true)
        ev[g] = v
        for i in range(k):
            keep[s + i] = True
    return keep, ev


def exclusive(pairs: pl.DataFrame, prob="p") -> pl.DataFrame:
    """Keep, for each S2/S3 record, only its most probable S1 candidate."""
    return pairs.filter(pl.col(prob) == pl.col(prob).max().over("r2")) \
                .unique("r2", keep="first")


def expected_f_select(pairs: pl.DataFrame, prob="p", empty_bias=0.0, extra_true=0.0,
                      max_n=40, min_p=1e-4) -> pl.DataFrame:
    """Return the selected (r1, r2) pairs maximising expected F0.5 per S1."""
    p = pairs.filter(pl.col(prob) >= min_p).sort(["r1", prob], descending=[False, True])
    r1 = p["r1"].to_numpy()
    if r1.shape[0] == 0:
        return p.clear()
    starts = np.flatnonzero(np.r_[True, r1[1:] != r1[:-1]])
    offsets = np.r_[starts, r1.shape[0]].astype(np.int64)
    keep, _ = _select(offsets, p[prob].to_numpy().astype(np.float64), float(empty_bias),
                      float(extra_true), int(max_n))
    return p.filter(pl.Series(keep))


def macro_f05(pred: pl.DataFrame, gt: pl.DataFrame, s1_rids) -> float:
    """pred, gt: (r1, r2) pair tables; s1_rids: all S1 entities in the evaluation set."""
    base = pl.DataFrame({"r1": s1_rids}).with_columns(pl.col("r1").cast(pred["r1"].dtype))
    npred = pred.group_by("r1").agg(pl.len().alias("np"))
    ngt = gt.group_by("r1").agg(pl.len().alias("nt"))
    tp = pred.join(gt, on=["r1", "r2"]).group_by("r1").agg(pl.len().alias("tp"))
    d = (base.join(npred, on="r1", how="left").join(ngt, on="r1", how="left")
             .join(tp, on="r1", how="left").fill_null(0))
    prec = pl.col("tp") / pl.col("np")
    rec = pl.col("tp") / pl.col("nt")
    f = (pl.when((pl.col("nt") == 0) & (pl.col("np") == 0)).then(1.0)
           .when((pl.col("nt") == 0) | (pl.col("np") == 0) | (pl.col("tp") == 0)).then(0.0)
           .otherwise((1 + BETA2) * prec * rec / (BETA2 * prec + rec)))
    return d.select(f.mean()).item()


def per_entity_f05(pred: pl.DataFrame, gt: pl.DataFrame, s1_rids) -> pl.DataFrame:
    base = pl.DataFrame({"r1": s1_rids}).with_columns(pl.col("r1").cast(pred["r1"].dtype))
    npred = pred.group_by("r1").agg(pl.len().alias("np"))
    ngt = gt.group_by("r1").agg(pl.len().alias("nt"))
    tp = pred.join(gt, on=["r1", "r2"]).group_by("r1").agg(pl.len().alias("tp"))
    d = (base.join(npred, on="r1", how="left").join(ngt, on="r1", how="left")
             .join(tp, on="r1", how="left").fill_null(0))
    prec = pl.col("tp") / pl.col("np")
    rec = pl.col("tp") / pl.col("nt")
    f = (pl.when((pl.col("nt") == 0) & (pl.col("np") == 0)).then(1.0)
           .when((pl.col("nt") == 0) | (pl.col("np") == 0) | (pl.col("tp") == 0)).then(0.0)
           .otherwise((1 + BETA2) * prec * rec / (BETA2 * prec + rec)))
    return d.with_columns(f.alias("f05"))
