"""Country-agnostic normalisation of business names and addresses.

Everything here is pure string processing. Two optional lookup tables are learned
from the *training* ground truth by ``learn_dicts.py`` (never from external data):

* ``translit``  - native-script token  -> Latin token (e.g. प्राइवेट -> private)
* ``comp_map``  - address component    -> canonical component (e.g. texas -> tx,
                  महाराष्ट्र -> maharashtra, calcutta -> kolkata)

Unknown native-script text falls back to ``anyascii`` transliteration.
"""
import re
import unicodedata

from anyascii import anyascii

_ZW = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)
_INDIC = re.compile(r"[ऀ-෿]")
_NON_ASCII = re.compile(r"[^\x00-\x7f]")

# ----------------------------------------------------------------------------- names
_ID_TAG = re.compile(r"\(\s*id\s*:?\s*\d*\s*\)", re.I)
_ALIAS = re.compile(
    r"^(.*?)\s+(?:doing\s+business\s+as|d/b/a|dba|trading\s+as|t/a|also\s+known\s+as|a/k/a|aka|"
    r"formerly\s+known\s+as|f/k/a|fka|formerly|previously\s+known\s+as|previously)\s*:?\s+(.+)$",
    re.I)
_TLD = re.compile(r"\.(?:com|net|org|co\.in|in|co|fr|biz|info|us|io|site|online)\b.*$")
_APOS = re.compile(r"(?<=[a-z0-9])['`’](?=[a-z])")
_NAME_JUNK = re.compile(r"[^a-z0-9 ]+")
_MS = re.compile(r"\bm\s*/\s*s\b")

# Canonical legal / professional designators (both sides are mapped identically).
LEGAL = {
    "private": "pvt", "pvt": "pvt", "prv": "pvt", "pte": "pvt", "privatelimited": "pvt",
    "limited": "ltd", "ltd": "ltd", "ltda": "ltd",
    "incorporated": "inc", "inc": "inc", "incorporation": "inc",
    "corporation": "corp", "corp": "corp", "corpn": "corp",
    "company": "co", "co": "co", "cie": "co", "compagnie": "co", "companies": "co",
    "llc": "llc", "llp": "llp", "lp": "lp", "pllc": "pllc", "plc": "plc", "pc": "pc",
    "pa": "pa", "lc": "lc", "ltdco": "ltd",
    "public": "public",
    "sarl": "sarl", "sas": "sas", "sasu": "sasu", "sa": "sa", "eurl": "eurl", "sci": "sci",
    "snc": "snc", "ei": "ei", "selarl": "selarl", "scop": "scop", "scp": "scp", "scm": "scm",
    "sem": "sem", "gie": "gie", "earl": "earl", "scea": "scea", "sca": "sca", "sel": "sel",
    "etablissements": "ets", "etablissement": "ets", "ets": "ets",
    "gmbh": "gmbh", "ag": "ag", "bv": "bv", "nv": "nv", "pty": "pty", "srl": "srl", "spa": "spa",
    "md": "md", "dds": "dds", "dmd": "dmd", "do": "do", "dc": "dc", "phd": "phd", "od": "od",
    "dpm": "dpm", "cpa": "cpa", "lcsw": "lcsw", "rn": "rn", "np": "np", "esq": "esq",
}
# Other abbreviations that alternate between sources ("Dupont Frs" / "Dupont Freres").
NAME_ABBR = {"frs": "freres"}
HONORIFIC = {"mr", "mrs", "ms", "dr", "smt", "shri", "sri", "shree", "sree", "messrs", "the",
             "mx", "mme", "mlle"}
STOP = {"of", "and", "et", "de", "du", "des", "la", "le", "les", "l", "d", "en", "au", "aux",
        "a", "an", "y", "e"}
# honorific-like prefixes are only dropped from the *core* when other tokens remain
_CORE_DROP = set(LEGAL) | set(LEGAL.values()) | HONORIFIC | STOP


def _to_latin(s: str, translit) -> tuple:
    """Transliterate native-script tokens (learned dictionary first, anyascii fallback)."""
    native = 0
    if _INDIC.search(s):
        native = 1
        out = []
        for t in s.split():
            if _INDIC.search(t):
                key = t.strip(".,()[]{}-_:;\"'")
                lat = translit.get(key) if translit else None
                if lat is None and translit:
                    lat = translit.get(key.rstrip("."))
                out.append(lat if lat is not None else anyascii(key))
            else:
                out.append(t)
        s = " ".join(out)
    if _NON_ASCII.search(s):
        s = anyascii(s)
    return s, native


def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s)


def norm_name(raw: str, translit=None) -> dict:
    """Return normalised name fields.

    nm_full : canonical tokens incl. legal designators
    nm_core : distinctive tokens (no legal / honorific / stop words)
    nm_sq   : squashed core (for website / handle style names)
    nm_alt  : core of the alias / brand part (``X dba Y`` -> X, ``Y | www.z.com`` -> z)
    """
    s = unicodedata.normalize("NFKC", raw or "").translate(_ZW)
    idtag = 0
    if "(" in s and _ID_TAG.search(s):
        s = _ID_TAG.sub(" ", s)
        idtag = 1
    alt = ""
    alias = 0
    if "|" in s:
        parts = [p for p in s.split("|") if p.strip()]
        if parts:
            s = parts[0]
            alt = " ".join(parts[1:])
            alias = 2
    m = _ALIAS.match(s)
    if m:
        alt, s = m.group(1), m.group(2)
        alias = 1
    s, native = _to_latin(s, translit)
    s = s.lower().strip()
    s = s.strip("\"' ")
    web = 0
    stripped = s.strip(" .-*>#<\"'[](){}")
    if stripped and " " not in stripped and (
            s.lstrip(" .-*>\"'").startswith(("@", "#")) or _TLD.search(stripped)
            or stripped.startswith("www.")
            or (stripped.endswith("com") and len(stripped) > 10)):
        w = stripped.lstrip("@#")
        if w.startswith("www."):
            w = w[4:]
        w = _TLD.sub("", w)
        if w.endswith("com") and len(w) > 10 and "." not in w:
            w = w[:-3]
        sq = _squash(w)
        if sq:
            return {"nm_full": sq, "nm_core": sq, "nm_sq": sq, "nm_legal": "", "nm_alt": "",
                    "nm_web": 1, "nm_alias": alias, "nm_native": native, "nm_idtag": idtag}
    s = s.replace("&", " ").replace("+", " ")
    s = _APOS.sub("", s)
    s = _MS.sub(" ", s)
    s = s.replace(".", "")
    s = _NAME_JUNK.sub(" ", s)
    toks = [LEGAL.get(t, NAME_ABBR.get(t, t)) for t in s.split()]
    # "private limited" style designators glued to the core ("prívate-limited" handled above)
    core = [t for t in toks if t not in _CORE_DROP]
    if not core:
        core = [t for t in toks if t not in LEGAL and t not in STOP] or toks
    legal = sorted({t for t in toks if t in LEGAL or t in LEGAL.values()})
    alt_core = ""
    if alt:
        a, _ = _to_latin(alt, translit)
        a = a.lower()
        a = _TLD.sub("", a.replace("www.", " "))
        a = _NAME_JUNK.sub(" ", _APOS.sub("", a).replace(".", ""))
        alt_core = " ".join(t for t in a.split() if t not in _CORE_DROP)
    return {"nm_full": " ".join(toks), "nm_core": " ".join(core), "nm_sq": "".join(core),
            "nm_legal": " ".join(legal), "nm_alt": alt_core, "nm_web": web, "nm_alias": alias,
            "nm_native": native, "nm_idtag": idtag}


# ----------------------------------------------------------------------------- addresses
_POBOX = re.compile(r"\b(?:p\s*\.?\s*o\s*\.?\s*box|post\s+box|pmb|box)\s*#?\s*\d+\w*", re.I)
_ORD = re.compile(r"^(\d+)(?:st|nd|rd|th|er|e|eme|ème|ieme|iéme)$")
_ADDR_JUNK = re.compile(r"[^a-z0-9/ ]+")
_DIGITS = re.compile(r"\d+")
NULLS = {"null", "<null>", "n/a", "na", "none", "nil", "-", "--", "unknown", "incorporated"}

ADDR_CANON = {
    # generic / US
    "street": "st", "st": "st", "str": "st", "saint": "st", "sainte": "ste", "ste": "ste",
    "road": "rd", "rd": "rd", "roda": "rd",
    "drive": "dr", "dr": "dr", "drv": "dr",
    "avenue": "ave", "ave": "ave", "av": "ave", "aven": "ave", "avn": "ave", "avenu": "ave",
    "lane": "ln", "ln": "ln",
    "court": "ct", "ct": "ct", "crt": "ct",
    "circle": "cir", "cir": "cir", "circ": "cir",
    "place": "pl", "pl": "pl", "plz": "plaza", "plaza": "plaza",
    "boulevard": "blvd", "blvd": "blvd", "bd": "blvd", "boul": "blvd", "bvd": "blvd",
    "highway": "hwy", "hwy": "hwy", "parkway": "pkwy", "pkwy": "pkwy",
    "terrace": "ter", "terr": "ter", "trail": "trl", "trl": "trl",
    "turnpike": "tpke", "tpke": "tpke", "tpk": "tpke", "square": "sq", "sq": "sq",
    "route": "rte", "rte": "rte", "rt": "rte", "expressway": "expy", "expy": "expy",
    "freeway": "fwy", "fwy": "fwy", "mount": "mt", "mt": "mt", "fort": "ft", "ft": "ft",
    "point": "pt", "pt": "pt", "heights": "hts", "hts": "hts", "junction": "jct",
    "center": "ctr", "centre": "ctr", "ctr": "ctr", "crossing": "xing",
    "north": "n", "south": "s", "east": "e", "west": "w",
    "northeast": "ne", "northwest": "nw", "southeast": "se", "southwest": "sw",
    "apartment": "apt", "apt": "apt", "appartement": "apt", "appt": "apt", "suite": "ste",
    "building": "bldg", "bldg": "bldg", "floor": "fl", "fl": "fl", "flr": "fl", "etage": "fl",
    "room": "rm", "rm": "rm", "township": "twp", "twp": "twp", "ownship": "twp",
    "county": "county", "cnty": "county",
    # France
    "rue": "rue", "r": "rue", "allee": "allee", "all": "allee", "chemin": "ch", "ch": "ch",
    "chem": "ch", "impasse": "imp", "imp": "imp", "cours": "crs", "crs": "crs", "quai": "quai",
    "q": "quai", "faubourg": "fbg", "fbg": "fbg", "residence": "res", "res": "res",
    "lotissement": "lot", "lot": "lot", "passage": "pas", "pass": "pas", "psg": "pas",
    "plce": "pl", "sentier": "sent", "sent": "sent", "bis": "b",
    "hameau": "ham", "cite": "cite", "cour": "cour",
    # India
    "nagar": "nagar", "ngr": "nagar", "colony": "colony", "col": "colony", "sector": "sector",
    "sec": "sector", "phase": "phase", "ph": "phase", "block": "block", "blk": "block",
    "near": "near", "nr": "near", "opposite": "opp", "opp": "opp", "behind": "behind",
    "ground": "ground", "gf": "ground",
    # ordinals written out
    "first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5", "sixth": "6",
    "seventh": "7", "eighth": "8", "ninth": "9", "tenth": "10",
}
# markers carrying no identity information
ADDR_DROP = {"no", "number", "num", "hno", "hn", "dno", "#"}
# "No 8", "N°8", "H.No 56", "D.No 4" ... -> keep only the number
_MARKER = re.compile(r"\b(?:h\s*\.?\s*no|d\s*\.?\s*no|s\s*\.?\s*no|no)\s*\.?\s*(?=\d)", re.I)


def norm_addr(raw: str, comp_map=None) -> dict:
    """Return normalised address fields.

    ad_tok  : canonical tokens (components flattened, order preserved)
    ad_comp : canonical components joined by '|'
    ad_num  : digit runs (leading zeros stripped) in order of appearance
    ad_hn   : house number = first digit run of the first component holding digits
    """
    s = unicodedata.normalize("NFKC", raw or "").translate(_ZW)
    s = s.replace('"', " ").replace("'", " ").replace("°", "o").strip()
    if not s:
        return {"ad_tok": "", "ad_comp": "", "ad_num": "", "ad_hn": "", "ad_empty": 1,
                "ad_pobox": 0, "ad_null": 0}
    if _NON_ASCII.search(s):
        s = anyascii(s)
    s = s.lower()
    pobox = 0
    if "box" in s or "pmb" in s:
        s2 = _POBOX.sub(" ", s)
        pobox = int(s2 != s)
        s = s2
    s = _MARKER.sub(" ", s)
    nulls = 0
    comps = []
    toks_all = []
    for c in s.split(","):
        c = " ".join(c.split())
        if not c:
            continue
        if c in NULLS:
            nulls += 1
            continue
        if comp_map:
            c = comp_map.get(c, c)
        c = c.replace("-", " ").replace(".", " ")
        c = _ADDR_JUNK.sub(" ", c)
        toks = []
        for t in c.split():
            if t in NULLS:
                nulls += 1
                continue
            m = _ORD.match(t)
            if m:
                t = m.group(1)
            if t.isdigit():
                t = t.lstrip("0") or "0"
            t = ADDR_CANON.get(t, t)
            if t in ADDR_DROP:
                continue
            if "/" in t and not any(ch.isdigit() for ch in t):
                t = t.replace("/", "")
                if not t:
                    continue
            toks.append(t)
        if toks:
            comps.append(" ".join(toks))
            toks_all.extend(toks)
    nums = []
    hn = ""
    for c in comps:
        d = _DIGITS.findall(c)
        if d and not hn:
            hn = d[0].lstrip("0") or "0"
        nums.extend(x.lstrip("0") or "0" for x in d)
    return {"ad_tok": " ".join(toks_all), "ad_comp": "|".join(comps), "ad_num": " ".join(nums),
            "ad_hn": hn, "ad_empty": int(not toks_all), "ad_pobox": pobox, "ad_null": nulls}


def raw_addr_components(raw: str) -> list:
    """Components used when learning ``comp_map`` (same pipeline, no mapping)."""
    s = unicodedata.normalize("NFKC", raw or "").translate(_ZW)
    s = s.replace('"', " ").replace("'", " ").replace("°", "o").strip()
    if _NON_ASCII.search(s):
        s = anyascii(s)
    s = s.lower()
    out = []
    for c in s.split(","):
        c = " ".join(c.split())
        if c and c not in NULLS:
            out.append(c)
    return out


def native_tokens(raw: str) -> list:
    """Whitespace tokens of a (possibly mixed-script) name, stripped of punctuation."""
    s = unicodedata.normalize("NFKC", raw or "").translate(_ZW)
    s = _ID_TAG.sub(" ", s)
    return [t.strip(".,()[]{}-_:;\"'") for t in s.split() if t.strip(".,()[]{}-_:;\"'")]
