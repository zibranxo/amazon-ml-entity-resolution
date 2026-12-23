"""Fine-tune a multilingual cross-encoder (xlm-roberta-base, MIT, 278M parameters) on the hard
candidate pairs and write its scores for out-of-fold train pairs and for test pairs.

Cross-fitting over the S1 folds (as the first stage): a model trained on some folds scores the
hard pairs of the other folds; test pairs are scored by every model and averaged later.

Usage: python ce_train.py <model_dir> <tag> <train_folds> <predict_folds> [epochs]
  e.g. ce_train.py hf/xlm-roberta-base A 0,1,2 3,4
Writes WORK_DIR/ce_<tag>_oof.parquet (r1, r2, ce) and WORK_DIR/ce_<tag>_test.parquet.
"""
import math
import os
import sys
import time

import numpy as np
import polars as pl
import torch
from transformers import AutoModelForSequenceClassification

from config import SEED, WORK_DIR

BATCH = int(os.environ.get("CE_BATCH", 256))
LR = float(os.environ.get("CE_LR", 2e-5))
WARMUP = 0.05
PAD = 1  # xlm-roberta pad id


def batches(ids: list, order: np.ndarray, bs: int):
    """Length-bucketed batches: sort chunks of 50 batches by length, then shuffle the batches."""
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        seqs = [ids[j] for j in idx]
        L = max(len(s) for s in seqs)
        x = np.full((len(seqs), L), PAD, dtype=np.int64)
        for k, s in enumerate(seqs):
            x[k, :len(s)] = s
        yield idx, torch.from_numpy(x)


def bucket_order(lengths: np.ndarray, bs: int, rng) -> np.ndarray:
    perm = rng.permutation(len(lengths))
    chunk = bs * 50
    out = []
    for s in range(0, len(perm), chunk):
        c = perm[s:s + chunk]
        c = c[np.argsort(lengths[c], kind="stable")]
        out.extend(np.array_split(c, max(1, math.ceil(len(c) / bs))))
    rng.shuffle(out)
    return np.concatenate(out) if out else perm


@torch.no_grad()
def predict(model, ids: list, dev) -> np.ndarray:
    model.eval()
    lengths = np.array([len(s) for s in ids])
    order = np.argsort(lengths, kind="stable")
    out = np.empty(len(ids), dtype=np.float32)
    for idx, x in batches(ids, order, 1024):
        x = x.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = model(input_ids=x, attention_mask=(x != PAD).long()).logits[:, 0]
        out[idx] = logit.float().cpu().numpy()
    return out


def main(model_dir, tag, train_folds, predict_folds, epochs=1):
    t0 = time.time()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    dev = torch.device("cuda")
    df = pl.read_parquet(WORK_DIR / "ce_train.parquet")
    tr = df.filter(pl.col("fold").is_in(train_folds))
    va_mask = rng.random(tr.height) < 0.01
    va, tr = tr.filter(pl.Series(va_mask)), tr.filter(~pl.Series(va_mask))
    ids, y = tr["ids"].to_list(), tr["y"].to_numpy().astype(np.float32)
    lengths = np.array([len(s) for s in ids])
    print(f"[{tag}] train {len(ids):,} pairs (pos {y.mean():.3f}), val {va.height:,}, "
          f"{torch.cuda.get_device_name(0)} ({time.time() - t0:.0f}s)", flush=True)

    model = AutoModelForSequenceClassification.from_pretrained(model_dir, num_labels=1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = epochs * math.ceil(len(ids) / BATCH)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / max(1, WARMUP * steps)) * max(0.0, (steps - s) / max(1, (1 - WARMUP) * steps)))
    lossf = torch.nn.BCEWithLogitsLoss()
    yt = torch.from_numpy(y)
    step = 0
    for ep in range(epochs):
        model.train()
        run = 0.0
        for idx, x in batches(ids, bucket_order(lengths, BATCH, rng), BATCH):
            x = x.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = model(input_ids=x, attention_mask=(x != PAD).long()).logits[:, 0]
            loss = lossf(logit.float(), yt[idx].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
            if step % 500 == 0:
                print(f"[{tag}] epoch {ep} step {step}/{steps} loss {run:.4f} ({time.time() - t0:.0f}s)", flush=True)
        vp = predict(model, va["ids"].to_list(), dev)
        vy = va["y"].to_numpy()
        q = 1 / (1 + np.exp(-vp))
        ll = -np.mean(vy * np.log(np.clip(q, 1e-7, 1)) + (1 - vy) * np.log(np.clip(1 - q, 1e-7, 1)))
        p1 = np.clip(va["p"].to_numpy(), 1e-7, 1 - 1e-7)
        ll1 = -np.mean(vy * np.log(p1) + (1 - vy) * np.log(1 - p1))
        hard = va["hard"].to_numpy()
        print(f"[{tag}] epoch {ep}: val logloss ce {ll:.4f} vs first stage {ll1:.4f}; "
              f"hard-only acc ce {np.mean((q[hard] > .5) == vy[hard]):.4f} vs first stage "
              f"{np.mean((p1[hard] > .5) == vy[hard]):.4f} ({time.time() - t0:.0f}s)", flush=True)

    pr = df.filter(pl.col("fold").is_in(predict_folds) & pl.col("hard"))
    ce = predict(model, pr["ids"].to_list(), dev)
    pr.select("r1", "r2").with_columns(pl.Series("ce", ce)).write_parquet(WORK_DIR / f"ce_{tag}_oof.parquet")
    print(f"[{tag}] OOF scored {pr.height:,} ({time.time() - t0:.0f}s)", flush=True)
    te = pl.read_parquet(WORK_DIR / "ce_test.parquet")
    ce = predict(model, te["ids"].to_list(), dev)
    te.select("r1", "r2").with_columns(pl.Series("ce", ce)).write_parquet(WORK_DIR / f"ce_{tag}_test.parquet")
    print(f"[{tag}] test scored {te.height:,} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    ints = lambda s: [int(v) for v in s.split(",")]
    main(sys.argv[1], sys.argv[2], ints(sys.argv[3]), ints(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 1)
