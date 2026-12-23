"""Word segmentation of website / handle style names ("technologiesgreen" -> technologies green).

The unigram vocabulary is built from the (unlabelled) names of the same split, so it also
covers vocabulary that only appears in the test set (e.g. French words).
"""
import math
import re
from collections import Counter

from textnorm import _CORE_DROP, LEGAL

_TOK = re.compile(r"[a-z0-9]+")
MAX_WORD = 24


def build_vocab(names, min_count=3) -> dict:
    """token -> -log p(token) from normalised (ascii, lowercase) full names."""
    c = Counter()
    for n in names:
        c.update(t for t in _TOK.findall(n) if len(t) >= 2)
    c = {t: v for t, v in c.items() if v >= min_count}
    total = sum(c.values())
    return {t: -math.log(v / total) for t, v in c.items()}


def segment(s: str, vocab: dict) -> list:
    """Minimum-cost segmentation; unknown characters cost a large penalty each."""
    n = len(s)
    if n == 0:
        return []
    unk = 25.0
    best = [0.0] + [math.inf] * n
    back = [0] * (n + 1)
    for i in range(1, n + 1):
        for j in range(max(0, i - MAX_WORD), i):
            w = s[j:i]
            cost = vocab.get(w)
            if cost is None:
                if i - j != 1:
                    continue
                cost = unk
            c = best[j] + cost
            if c < best[i]:
                best[i] = c
                back[i] = j
    out = []
    i = n
    while i > 0:
        j = back[i]
        out.append(s[j:i])
        i = j
    out.reverse()
    # merge runs of unknown single characters back into one token
    merged = []
    for w in out:
        if len(w) == 1 and w not in vocab and merged and len(merged[-1]) >= 1 and merged[-1] not in vocab:
            merged[-1] += w
        else:
            merged.append(w)
    return merged


def segmented_core(sq: str, vocab: dict) -> tuple:
    """(core string, full string) for a squashed web/handle name."""
    toks = [LEGAL.get(t, t) for t in segment(sq, vocab)]
    core = [t for t in toks if t not in _CORE_DROP]
    if not core:
        core = toks
    return " ".join(core), " ".join(toks)
