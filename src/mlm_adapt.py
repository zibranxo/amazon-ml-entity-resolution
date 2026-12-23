"""Language-adaptive MLM pretraining of the cross-encoder backbone on the 'name ; address' text of the
countries WITHOUT training labels (all their test records, S1 and S2/S3), plus a small sample of the
labelled countries' test records so the encoder does not drift away from them. Unlabelled text only;
no labels, no pairs.

Usage: python mlm_adapt.py <base_model_dir> <out_dir> [epochs]
"""
import math
import os
import sys
import time

import numpy as np
import polars as pl
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from config import SEED
from io_utils import read_all, read_source

BATCH = int(os.environ.get("MLM_BATCH", 256))
LR = float(os.environ.get("MLM_LR", 2e-5))
MAX_LEN = 64
LABELLED_FRAC = float(os.environ.get("MLM_LABELLED_FRAC", 0.08))


def corpus(rng) -> list:
    raw = read_all("test")
    labelled = read_source("train", 1)["country"].unique().to_list()
    n = raw["business_name"].fill_null("").str.replace_all(r"\s+", " ").str.strip_chars()
    a = raw["business_address"].fill_null("").str.replace_all(r"\s+", " ").str.strip_chars()
    txt = raw.select((n + " ; " + a).alias("t"), "country")
    keep = ~txt["country"].is_in(labelled).to_numpy() | (rng.random(txt.height) < LABELLED_FRAC)
    txt = txt.filter(pl.Series(keep))
    print("corpus by country:", sorted(txt.group_by("country").len().rows()), flush=True)
    return txt["t"].to_list()


def mask(ids: torch.Tensor, attn: torch.Tensor, tok, gen) -> tuple:
    labels = ids.clone()
    special = (ids == tok.cls_token_id) | (ids == tok.sep_token_id) | (attn == 0)
    m = (torch.rand(ids.shape, generator=gen) < 0.15) & ~special
    labels[~m] = -100
    ids = ids.clone()
    r = torch.rand(ids.shape, generator=gen)
    ids[m & (r < 0.8)] = tok.mask_token_id
    rnd = m & (r >= 0.8) & (r < 0.9)
    ids[rnd] = torch.randint(len(tok), ids.shape, generator=gen)[rnd]
    return ids, labels


def main(base: str, out: str, epochs=1):
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    gen = torch.Generator().manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(base)
    txt = corpus(rng)
    if os.environ.get("MLM_LIMIT"):  # smoke test
        txt = txt[:int(os.environ["MLM_LIMIT"])]
    enc = tok(txt, truncation=True, max_length=MAX_LEN)["input_ids"]
    lengths = np.array([len(e) for e in enc])
    print(f"{len(enc):,} texts, mean length {lengths.mean():.1f} ({time.time() - t0:.0f}s)", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForMaskedLM.from_pretrained(base).to(dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = epochs * math.ceil(len(enc) / BATCH)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps - warm)))
    step, run = 0, None
    for ep in range(epochs):
        # length-bucketed batches in random order
        order = np.argsort(lengths + rng.random(len(lengths)) * 4)
        chunks = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]
        rng.shuffle(chunks)
        for idx in chunks:
            L = int(lengths[idx].max())
            ids = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
            for j, i in enumerate(idx):
                ids[j, :lengths[i]] = torch.tensor(enc[i])
            attn = (ids != tok.pad_token_id).long()
            x, y = mask(ids, attn, tok, gen)
            with torch.autocast(dev.type, dtype=torch.bfloat16):
                loss = model(input_ids=x.to(dev), attention_mask=attn.to(dev), labels=y.to(dev)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()
            if step % 500 == 0 or step == 1:
                print(f"[mlm] epoch {ep} step {step}/{steps} loss {run:.4f} ({time.time() - t0:.0f}s)", flush=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    print(f"saved {out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1)
