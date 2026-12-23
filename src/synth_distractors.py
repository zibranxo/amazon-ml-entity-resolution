"""Synthetic distractor records for the TRAIN split, so that training has the test mixture.

The test split has about twice as many distractors (S2/S3 records matching no S1 entity) per S1 entity
as train. The generator makes a distractor by copying an S1 entity with the usual source noise and
perturbing it (see HANDOFF §3.1). Here the same process is imitated from the training data only:

  1. edit signatures are learned from real train distractors D and their parent P (the top-1
     retrieved S1 of D):
       - name: an abstract, position-anchored token edit script (insert at start / end / before
         the legal form / in the middle, replace or delete a core token, replace or delete the
         legal form), or 'other' (the name is replaced entirely);
       - address: 'same' (+ a signed offset applied to the k-th number), 'empty', or 'other'
         (a different address altogether);
  2. a synthetic distractor takes a parent S1 entity (drawn like the parents of real distractors),
     one of the parent's *genuine* S2/S3 copies (so it carries realistic noise), and applies a
     signature drawn from the real ones with the same country, script and legal form.
Whole signatures are sampled, so the joint frequencies of the edit types are those of the real
distractors. The number of synthetic records per country brings train to the test distractor
rate, estimated label-free from the share of offset-coded top-1 pairs (features.DISTRACTOR_OFFSETS).

Usage (after prepare/retrieval of train AND test):
  python synth_distractors.py analyze            -> signature pool + rates (WORK_DIR/synth_sigs.parquet)
  python synth_distractors.py write <out_data_dir> [rate_scale]
        -> <out_data_dir>/{train,test}/... : train S2/S3 files = originals + synthetic records,
           other files symlinked; WORK_DIR/synth_meta.parquet describes every synthetic record.
"""
import difflib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from anyascii import anyascii
from rapidfuzz import fuzz

from config import DATA_DIR, SEED, WORK_DIR
from features import DISTRACTOR_OFFSETS
from io_utils import read_all
from textnorm import _INDIC, HONORIFIC, LEGAL

_PUNCT = re.compile(r"[^\w]+")
_DIG = re.compile(r"\d+")
MAX_OFFSET = 25
MAX_OPS = 3

_TR = None      # native token -> Latin canonical token (dicts.json)
_INV = None     # (script block, Latin token) -> native token, to render added words in the copy's script
_STRIP = ".,()[]{}-_:;\"'"


def _set_translit(tr: dict):
    global _TR, _INV
    _TR, _INV = tr, {}
    for nat, lat in tr.items():
        _INV.setdefault((_block(nat), lat), nat)


def _block(s: str):
    m = _INDIC.search(s)
    return ord(m.group()) // 128 if m else None


def _canon(tok: str) -> str:
    """Latin, lower-case, punctuation-free form; legal designators in canonical form (pvt, ltd, ...)."""
    if _INDIC.search(tok):
        t = tok.strip(_STRIP)
        lat = (_TR or {}).get(t) or (_TR or {}).get(t.rstrip("."))
        c = _PUNCT.sub("", (lat if lat is not None else anyascii(t)).lower())
    else:
        c = _PUNCT.sub("", anyascii(tok).lower())
    return LEGAL.get(c, c)


def _render(words: list, g: str) -> list:
    """Added words in the script of the copy g (native block of g, else Latin)."""
    b = _block(g)
    out = []
    for w in words:
        if b is None and _INDIC.search(w):
            out.append(_canon(w).title() or w)
        elif b is not None and _block(w) != b:
            nat = _INV.get((b, _canon(w))) if _INV else None
            out.append(nat or (_canon(w).title() if _INDIC.search(w) else w) or w)
        else:
            out.append(w)
    return out


def _legal(c: str) -> bool:
    return c in LEGAL


def legal_key(name: str) -> str:
    """Canonical legal designators of a name, e.g. 'pvt+ltd' ('' when none)."""
    return "+".join(LEGAL[c] for c in (_canon(t) for t in name.split()) if _legal(c))


# ---------------------------------------------------------------------------------------- names
def name_signature(p: str, d: str):
    """Abstract edit script turning parent name p into distractor name d, or 'other'."""
    pt, dt = p.split(), d.split()
    pc, dc = [_canon(t) for t in pt], [_canon(t) for t in dt]
    # tokens of d that are noisy copies of a p token (typos, case, accents) count as equal
    for j, c in enumerate(dc):
        if c in pc or len(c) < 4:
            continue
        best = max(pc, key=lambda q: fuzz.ratio(c, q), default=None)
        if best is not None and fuzz.ratio(c, best) >= 80:
            dc[j] = best
    core = [c for c in pc if c and not _legal(c) and c not in HONORIFIC]
    if core and sum(c in dc for c in core) / len(core) < 0.34:
        return {"kind": "other"}
    ops = []
    n = max(len(pc), 1)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, pc, dc, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        words = dt[j1:j2]
        if tag == "insert":
            if i1 == 0:
                at = "start"
            elif i1 >= len(pc):
                at = "end"
            elif _legal(pc[i1]):
                at = "before_legal"
            else:
                at = "mid"
            ops.append({"op": "insert", "at": at, "pos": i1 / n, "words": words})
        else:
            tgt = pc[i1:i2]
            if any(_legal(c) for c in tgt) and all(_legal(c) for c in tgt if c):
                ops.append({"op": tag, "at": "legal", "legal": [LEGAL[c] for c in tgt if c], "words": words})
            else:
                ops.append({"op": tag, "at": "core", "pos": i1 / n, "len": i2 - i1, "words": words})
    if len(ops) > MAX_OPS:
        return {"kind": "other"}
    return {"kind": "edit", "ops": ops}


def apply_name(sig: dict, g: str, other_name: str) -> str:
    if sig["kind"] == "other":
        return other_name
    gt = g.split()
    if not gt:
        return g
    for op in sig["ops"]:
        gc = [_canon(t) for t in gt]
        legal_idx = [i for i, c in enumerate(gc) if _legal(c)]
        core_idx = [i for i, c in enumerate(gc) if c and not _legal(c)]
        w = _render(op["words"], g)
        if op["op"] == "insert":
            if op["at"] == "start":
                gt = w + gt
            elif op["at"] == "end":
                gt = gt + w
            elif op["at"] == "before_legal" and legal_idx:
                gt = gt[:legal_idx[0]] + w + gt[legal_idx[0]:]
            else:
                k = min(len(gt), max(1, round(op["pos"] * len(gt))))
                gt = gt[:k] + w + gt[k:]
        elif op["at"] == "legal":
            # the legal tokens named by the op (last occurrences), else the last legal tokens
            n = len(op["legal"])
            same = [i for i in legal_idx if LEGAL[gc[i]] in op["legal"]][-n:]
            tgt = same or legal_idx[-n:]
            if tgt:
                keep = [t for i, t in enumerate(gt) if i not in set(tgt)]
                at = tgt[0] - sum(1 for i in tgt if i < tgt[0])
                gt = keep[:at] + (w if op["op"] == "replace" else []) + keep[at:]
            elif op["op"] == "replace":
                gt = gt + w
        else:
            if not core_idx or (op["op"] == "delete" and len(core_idx) <= op["len"]):
                continue
            k = core_idx[min(len(core_idx) - 1, int(op["pos"] * len(core_idx)))]
            kk = min(len(gt), k + op["len"])
            gt = gt[:k] + (w if op["op"] == "replace" else []) + gt[kk:]
        if not gt:
            return g
    return " ".join(gt)


# -------------------------------------------------------------------------------------- address
def _alpha(tok_str: str) -> set:
    return {t for t in (tok_str or "").split() if not t.isdigit()}


def addr_signature(p: str, d: str, p_tok: str, d_tok: str):
    if not d.strip() or d.strip().upper() in ("NULL", "<NULL>"):
        return {"kind": "empty"} if p.strip() else {"kind": "same"}
    a, b = _alpha(p_tok), _alpha(d_tok)
    if a and b and len(a & b) / len(a | b) < 0.3:
        return {"kind": "other"}
    pv = [int(m) for m in _DIG.findall(p)]
    dv = [int(m) for m in _DIG.findall(d)]
    dset = set(dv)
    free_d = [v for v in dv if v not in set(pv)]
    for k, v in enumerate(pv):
        if v in dset or not free_d:
            continue
        diffs = [x - v for x in free_d if 0 < abs(x - v) <= MAX_OFFSET]
        if diffs:
            return {"kind": "same", "off": min(diffs, key=abs), "k": k}
    return {"kind": "same"}


def apply_addr(sig: dict, g: str, parent: str, other_addr: str):
    """Perturbed address, or None when the copy g no longer contains the number the offset applies to."""
    if sig["kind"] == "empty":
        return ""
    if sig["kind"] == "other":
        return other_addr
    if "off" not in sig:
        return g
    pv = [int(m) for m in _DIG.findall(parent)]
    if sig["k"] >= len(pv):
        return None
    # the parent's k-th number, located in the (reordered, noisy) copy
    m = next((r for r in _DIG.finditer(g) if int(r.group()) == pv[sig["k"]]), None)
    if m is None:
        return None
    v = int(m.group()) + sig["off"]
    if v <= 0:
        v = int(m.group()) - sig["off"]
    return g[:m.start()] + str(v) + g[m.end():]


def _weak(ns: dict, as_: dict) -> bool:
    """Signatures whose only visible change is a legal-form edit (or nothing) at the same address:
    applied to a noisy copy they are indistinguishable from source noise, so they are not used."""
    if as_["kind"] != "same" or "off" in as_ or ns["kind"] == "other":
        return False
    return all(o["at"] == "legal" or all(_legal(_canon(w)) or not _canon(w) for w in o["words"])
               for o in ns["ops"])


def _toks(name: str) -> list:
    return sorted(c for c in (_canon(t) for t in (name or "").split()) if c)


# ----------------------------------------------------------------------------------------- data
def _load():
    raw = read_all("train").with_row_index("rid")
    norm = pl.read_parquet(WORK_DIR / "train_norm.parquet", columns=["ad_tok", "ad_hn"]).with_row_index("rid")
    gt = pl.read_parquet(WORK_DIR / "train_gt_rid.parquet").select("r1", "r2")
    return raw, norm, gt


def offset_coded_rate(split: str) -> pl.DataFrame:
    """Per country: share of S2/S3 records whose top-1 S1 differs by a distractor offset, and #S1."""
    norm = pl.read_parquet(WORK_DIR / f"{split}_norm.parquet", columns=["src", "country", "ad_hn"]).with_row_index("rid")
    top = pl.read_parquet(WORK_DIR / f"{split}_cand.parquet", columns=["r1", "r2", "rk2"]).filter(pl.col("rk2") == 1)
    h = norm.select("rid", pl.col("ad_hn").cast(pl.Int64, strict=False).alias("h"))
    d = (top.join(h.rename({"rid": "r1", "h": "ha"}), on="r1").join(h.rename({"rid": "r2", "h": "hx"}), on="r2")
            .join(norm.select(pl.col("rid").alias("r2"), "country"), on="r2")
            .with_columns((pl.col("ha") - pl.col("hx")).abs().is_in(list(DISTRACTOR_OFFSETS)).alias("off")))
    n1 = norm.filter(pl.col("src") == 1).group_by("country").agg(pl.len().alias("n_s1"))
    n23 = norm.filter(pl.col("src") != 1).group_by("country").agg(pl.len().alias("n_x"))
    off = d.group_by("country").agg(pl.col("off").sum().alias("n_off"))
    return n1.join(n23, on="country").join(off, on="country").with_columns(
        (pl.col("n_off") / pl.col("n_s1")).alias("off_per_s1"))


def analyze():
    t0 = time.time()
    _set_translit(json.load(open(WORK_DIR / "dicts.json", encoding="utf-8"))["translit"])
    raw, norm, gt = _load()
    top = pl.read_parquet(WORK_DIR / "train_cand.parquet", columns=["r1", "r2", "rk2"]).filter(pl.col("rk2") == 1)
    dis = top.filter(~pl.col("r2").is_in(gt["r2"].unique().implode())).select("r1", "r2")
    R = raw.select("rid", "business_name", "business_address", "country")
    N = norm.select("rid", "ad_tok")
    d = (dis.join(R.rename({"rid": "r1", "business_name": "pn", "business_address": "pa"}), on="r1")
            .join(R.rename({"rid": "r2", "business_name": "dn", "business_address": "da"}).drop("country"), on="r2")
            .join(N.rename({"rid": "r1", "ad_tok": "pt"}), on="r1").join(N.rename({"rid": "r2", "ad_tok": "dt"}), on="r2"))
    print(f"{d.height:,} real distractors with a top-1 parent ({time.time() - t0:.0f}s)", flush=True)
    nsig, asig = [], []
    for pn, dn, pa, da, pt, dt in zip(d["pn"], d["dn"], d["pa"], d["da"], d["pt"], d["dt"]):
        nsig.append(json.dumps(name_signature(pn or "", dn or ""), ensure_ascii=False))
        asig.append(json.dumps(addr_signature(pa or "", da or "", pt or "", dt or ""), ensure_ascii=False))
    sigs = d.select("r1", "r2", "country", "dn").with_columns(
        pl.Series("nsig", nsig), pl.Series("asig", asig),
        pl.col("dn").str.contains(_INDIC.pattern).alias("native"),
        pl.Series("pleg", [legal_key(x or "") for x in d["pn"]])).drop("dn")
    sigs.write_parquet(WORK_DIR / "synth_sigs.parquet")
    print(f"signatures extracted ({time.time() - t0:.0f}s)", flush=True)
    s = sigs.with_columns(pl.col("nsig").str.json_path_match("$.kind").alias("nk"),
                          pl.col("asig").str.json_path_match("$.kind").alias("ak"),
                          pl.col("asig").str.contains('"off"').alias("has_off"),
                          pl.col("nsig").str.contains(r'"ops": \[\]').alias("no_name_edit"))
    print(s.group_by("country", "nk", "ak").agg(pl.len()).sort("country", "len", descending=[False, True]))
    print(s.group_by("country").agg(pl.col("has_off").mean(), pl.col("no_name_edit").mean(),
                                    (pl.col("no_name_edit") & ~pl.col("has_off") & (pl.col("ak") == "same")).mean()
                                    .alias("no_signal")))
    offs = [json.loads(a).get("off") for a in s.filter(pl.col("has_off"))["asig"].head(200_000)]
    print("signed offsets:", sorted(pl.Series(offs).value_counts().sort("count", descending=True).head(20).rows()))
    for c in ("US", "India"):
        print(c, "examples:", s.filter((pl.col("country") == c) & (pl.col("nk") == "edit")).sample(12, seed=1)["nsig"].to_list())
    rates = offset_coded_rate("train").join(offset_coded_rate("test"), on="country", how="full", suffix="_test")
    print(rates)
    rates.write_parquet(WORK_DIR / "synth_rates.parquet")


def write(out_dir: Path, rate_scale: float = 1.0):
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    _set_translit(json.load(open(WORK_DIR / "dicts.json", encoding="utf-8"))["translit"])
    raw, norm, gt = _load()
    sigs = pl.read_parquet(WORK_DIR / "synth_sigs.parquet")
    rates = pl.read_parquet(WORK_DIR / "synth_rates.parquet")
    # distractors per S1 in train, per country; target = train * (offset-coded rate ratio test/train)
    matched = gt["r2"].unique().implode()
    n_dis = (raw.filter((pl.col("src") != 1) & ~pl.col("rid").is_in(matched))
                .group_by("country").agg(pl.len().alias("n_dis")))
    plan = (rates.filter(pl.col("n_s1").is_not_null()).join(n_dis, on="country")
                 .with_columns((pl.col("n_dis") / pl.col("n_s1")).alias("dis_per_s1"),
                               (pl.col("off_per_s1_test") / pl.col("off_per_s1")).alias("ratio"))
                 .with_columns((pl.col("dis_per_s1") * pl.col("ratio")).alias("target_per_s1"))
                 .with_columns(((pl.col("target_per_s1") - pl.col("dis_per_s1")) * pl.col("n_s1") * rate_scale)
                               .clip(0).round().cast(pl.Int64).alias("n_synth")))
    print(plan.select("country", "n_s1", "dis_per_s1", "ratio", "target_per_s1", "n_synth"), flush=True)

    R = raw.select("rid", "business_name", "business_address", "country", "src")
    copies = gt.join(R.rename({"rid": "r2"}), on="r2").select("r1", "r2", "src", "business_name", "business_address",
                                                               "country")
    rows, meta = [], []
    stats = {}
    allname = dict(zip(R["rid"].to_list(), R["business_name"].to_list()))
    for country, n_synth in plan.select("country", "n_synth").iter_rows():
        if not n_synth:
            continue
        sc = sigs.filter(pl.col("country") == country)
        # copies of each parent: (r2, src, name, address, native)
        cc = copies.filter(pl.col("country") == country)
        by_parent = {}
        for r1, r2, src, n, a in cc.select("r1", "r2", "src", "business_name", "business_address").iter_rows():
            by_parent.setdefault(r1, []).append((r2, src, n or "", a or "", bool(_INDIC.search(n or ""))))
        pr = R.filter(pl.col("country") == country).select("rid", "business_name", "business_address")
        pname = dict(zip(pr["rid"].to_list(), pr["business_name"].to_list()))
        paddr = dict(zip(pr["rid"].to_list(), pr["business_address"].to_list()))
        # parents drawn like the parents of real distractors, restricted to entities with a genuine copy
        par = [r for r in sc["r1"].to_list() if r in by_parent]
        # signature pools by (script of the distractor, legal form of its parent); weak ones dropped
        pools, pools_s, n_weak = {}, {}, 0
        for nat, pleg, ns, as_, r1, r2 in sc.select("native", "pleg", "nsig", "asig", "r1", "r2").iter_rows():
            ns, as_ = json.loads(ns), json.loads(as_)
            if _weak(ns, as_):
                n_weak += 1
                continue
            # did the real distractor change the vocabulary of the name (not only order/case/typos)?
            ns["changes_name"] = ns["kind"] == "other" or set(_toks(allname[r1])) != set(_toks(allname[r2]))
            pools.setdefault((nat, pleg), []).append((ns, as_, r2))
            pools_s.setdefault(nat, []).append((ns, as_, r2))
        others = raw.filter((pl.col("country") == country) & (pl.col("src") != 1))
        on = others["business_name"].to_list()
        oa = [a for a in others["business_address"].to_list() if a and a.strip()]
        tries = fails = 0
        done = 0
        keep, keep_n = None, 0
        while done < n_synth:
            tries += 1
            p = par[int(rng.integers(0, len(par)))]
            cps = by_parent[p]
            c = cps[int(rng.integers(0, len(cps)))]
            if keep is not None and keep_n < 20:
                # a signature that failed on the previous parent is retried on new parents, so that
                # the class frequencies stay those of the real distractors
                ns, as_, sig_r2 = keep
                keep_n += 1
            else:
                pleg = legal_key(pname[p] or "")
                pool = pools.get((c[4], pleg))
                if pool is None or len(pool) < 50:
                    pool = pools_s.get(c[4]) or pools_s[False]
                ns, as_, sig_r2 = pool[int(rng.integers(0, len(pool)))]
                keep, keep_n = (ns, as_, sig_r2), 0
            if "off" in as_:
                # the offset needs a copy that still carries the parent's number
                pv = [int(m) for m in _DIG.findall(paddr[p] or "")]
                if as_["k"] >= len(pv):
                    fails += 1
                    continue
                ok = [x for x in cps if pv[as_["k"]] in {int(m) for m in _DIG.findall(x[3])}]
                if not ok:
                    fails += 1
                    continue
                c = ok[int(rng.integers(0, len(ok)))]
            name = apply_name(ns, c[2], on[int(rng.integers(0, len(on)))])
            addr = apply_addr(as_, c[3], paddr[p] or "", oa[int(rng.integers(0, len(oa)))])
            if (addr is None or (addr == c[3] and _toks(name) == _toks(c[2]))
                    or (ns["changes_name"] and set(_toks(name)) == set(_toks(c[2])))):
                fails += 1
                continue
            rows.append((c[1], name.replace("\t", " "), addr.replace("\t", " "), country))
            meta.append((int(p), int(c[0]), int(sig_r2), ns["kind"], as_["kind"], "off" in as_))
            done += 1
            keep = None
        stats[country] = dict(n=n_synth, weak_signatures_dropped=n_weak, rejected=fails, tries=tries)
        print(f"{country}: {n_synth:,} synthetic distractors, {stats[country]} ({time.time() - t0:.0f}s)", flush=True)

    ids = [f"S{src}-SYN{i:08d}" for i, (src, *_rest) in enumerate(rows)]
    syn = pl.DataFrame({"entity_id": ids, "business_name": [r[1] for r in rows],
                        "business_address": [r[2] for r in rows], "country": [r[3] for r in rows],
                        "src": [r[0] for r in rows]})
    pl.DataFrame(meta, schema=["parent_r1", "copy_r2", "sig_r2", "name_kind", "addr_kind", "has_off"],
                 orient="row").with_columns(pl.Series("entity_id", ids)).write_parquet(WORK_DIR / "synth_meta.parquet")
    for split in ("train", "test"):
        (out_dir / split).mkdir(parents=True, exist_ok=True)
    for f in ("train_source1.tsv", "train_ground_truth.tsv"):
        _link(DATA_DIR / "train" / f, out_dir / "train" / f)
    for f in ("test_source1.tsv", "test_source2.tsv", "test_source3.tsv"):
        _link(DATA_DIR / "test" / f, out_dir / "test" / f)
    for src in (2, 3):
        path = out_dir / "train" / f"train_source{src}.tsv"
        with open(path, "w", encoding="utf-8", newline="\n") as out:
            with open(DATA_DIR / "train" / f"train_source{src}.tsv", encoding="utf-8", newline="") as inp:
                for line in inp:
                    out.write(line if line.endswith("\n") else line + "\n")
            for r in syn.filter(pl.col("src") == src).select("entity_id", "business_name", "business_address",
                                                              "country").iter_rows():
                out.write("\t".join(r) + "\n")
    print(f"wrote {syn.height:,} synthetic records to {out_dir} ({time.time() - t0:.0f}s)")
    print(syn.sample(30, seed=2).select("entity_id", "business_name", "business_address").rows())


def _link(src: Path, dst: Path):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src, dst)


if __name__ == "__main__":
    if sys.argv[1] == "analyze":
        analyze()
    elif sys.argv[1] == "write":
        write(Path(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 1.0)
    else:
        raise SystemExit(__doc__)
