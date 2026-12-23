# Amazon ML Challenge 2026 — Entity Resolution

> Group project (`amazon-ml-entity-resolution`) submitted as **Team SuperNova** for the **Amazon ML Challenge 2026**.

An end-to-end multilingual entity resolution pipeline that links reference business records from **Source 1** to matching records in **Sources 2 and 3** across the **US, India, and France**. It combines domain-specific normalization, capped inverted-index blocking, cross-fitted LightGBM pair scoring, `XLM-RoBERTa-large` cross-encoder reranking with masked-language-model (MLM) adaptation for unlabeled French data, and collective second-stage ranking with one-to-one assignment constraints.

---

## Key Results

Results reported from the final submission (`v11`) and five-fold cross-validation:

| Metric | Score | Scope |
| --- | ---: | --- |
| Macro F0.5 | **0.988936** | Public leaderboard (`v11`, final with French MLM adaptation) |
| Macro F0.5 | 0.988731 | Public leaderboard (`v10`, before French MLM adaptation) |
| Macro F0.5 | 0.99097 | 5-fold out-of-fold validation (US & India, test-like distractor rate) |
| Candidate retrieval recall | 98.97% US / 98.46% India | Labeled true pairs surviving Stage 1 blocking |

Adapting the cross-encoder backbone to unlabeled French test records via MLM improved the public leaderboard macro F0.5 by **+0.000205** over `v10` (France had no training labels).

---

## Pipeline Architecture

```mermaid
flowchart TD
    A["Raw Sources 1, 2 & 3 (US, India, France)"] --> B["Stage 1: Normalize, Block & Base Matcher<br/>(learn_dicts, prepare, retrieval, build_pairs, induce_comp_map)"]
    B --> C["Stage 2: Enriched Features & 5-Fold LightGBM<br/>(add_features, train_matcher m0..m4)"]
    C --> D["Stage 3 (GPU): Hard-Pair Cross-Encoders<br/>(ce_prep + 5x xlm-roberta-large L0..L4)"]
    D --> E["Stage 4: Collective Stacking v10<br/>(stack.py, tune_decision.py, predict.py)"]
    A --> F["Stage 5 (GPU): French MLM Adaptation<br/>(mlm_adapt.py + 2x xlm-roberta-large FR0, FR1)"]
    E --> G["Stage 6: Score Stitching & Final Submission v11<br/>(ce_stitch.py, predict.py)"]
    F --> G
    G --> H["matching_results.tsv & candidate_pairs.tsv"]
```

### Stage Breakdown

1. **Normalization, Blocking & Base Model (`run_pipeline.sh` Stage 1)**
   - Standardizes Unicode/transliteration (`anyascii` + learned transliteration dictionary), business suffixes, web identifiers, and address tokens/numbers.
   - Runs **reverse capped inverted-index retrieval** per country (`src/blocking.py`): each Source 2/3 record queries its top-`k` (`k=12` default) Source 1 candidates across **12 hashed composite key families** (`TF`, `TW`, `T1`, `T2`, `SQ`, `FN`, `FA`, `TA`, `TN`, `NA`, `AA`, `IN`), plus an address-only channel (`NA`, `AA`, `ka=3`).
   - Uses out-of-fold base LightGBM matchers (`mA`, `mB`) on test pairs to induce additional label-free test address aliases (`induce_comp_map.py`), then re-runs test preparation, retrieval, and pair feature generation.
2. **Feature Enrichment & First-Stage LightGBM (`Stage 2`)**
   - Adds signed number-offset features (`hn_soff`, `num_off_fwd`, `num_off_bwd`) via `add_features.py`.
   - Trains five cross-fitted LightGBM binary classifiers (`m0`–`m4`) partitioned by Source 1 entity folds, excluding distribution-shifted S1-degree features (`r1_n`, `rk1`).
3. **Hard-Pair Cross-Encoder Reranking (`Stage 3`, GPU)**
   - Selects ambiguous/contested candidate pairs plus a small easy sample (`CE_EASY_FRAC=0.06`) via `ce_prep.py` (using the `FacebookAI/xlm-roberta-base` tokenizer).
   - Fine-tunes five cross-fitted `FacebookAI/xlm-roberta-large` sequence classifiers (`L0`–`L4`, BF16, AdamW, `lr=1e-5`, batch size `128`, 2 epochs) to produce OOF and test logits.
4. **Collective Second-Stage Stacking — `v10` (`Stage 4`)**
   - `stack.py` re-scores each candidate pair using first-stage pair features, cross-encoder scores, and **competition features** across other Source 1 entities claiming the same Source 2/3 record (avoiding S1-side aggregation features that could leak replicated distractors).
   - `tune_decision.py` tunes the decision rule (`decision.json`) on OOF predictions; `predict.py` exports `v10` outputs.
5. **Language-Adaptive MLM Pretraining for France (`Stage 5`, GPU)**
   - Runs 1 epoch of masked language modeling (`mlm_adapt.py`) on unlabeled `business_name ; business_address` text from countries without training labels (plus an 8% sample of labeled countries' test records to prevent drift).
   - Fine-tunes two additional `xlm-roberta-large` cross-encoders (`FR0`, `FR1`) from the adapted checkpoint.
6. **Score Stitching & Final Submission — `v11` (`Stage 6`)**
   - `ce_stitch.py` replaces the cross-encoder test logits for unlabeled countries (France) with the mean of `FR0` and `FR1`, leaving labeled countries unchanged.
   - `predict.py` applies the tuned decision rule and enforces exclusivity (at most one Source 1 assignment per Source 2/3 record), writing `matching_results.tsv` and `candidate_pairs.tsv`.

---

## Project Structure

```text
├── run_pipeline.sh          # End-to-end 6-stage pipeline runner (supports partial STAGES="...")
├── requirements.txt         # Exact Python/CUDA dependency versions
└── src/
    ├── config.py            # Environment paths (BER_DATA_DIR, RUN_DIR/BER_WORK_DIR, BER_OUT_DIR), SEED=2026
    ├── io_utils.py          # TSV I/O helpers and submission writers
    ├── textnorm.py          # Name/address normalization and tokenization
    ├── learn_dicts.py       # Transliteration dictionary and fold split generation
    ├── make_folds.py        # Source 1 entity fold partitioning
    ├── prepare.py           # Dataset normalization driver
    ├── induce_comp_map.py   # Label-free address alias induction from base test scores
    ├── blocking.py          # 12-family capped inverted-index retrieval
    ├── retrieval.py         # Per-country candidate generation driver
    ├── features.py          # Pairwise lexical, address, number, and retrieval features
    ├── build_pairs.py       # Feature table builder
    ├── add_features.py      # Signed number-offset features (v6)
    ├── train_matcher.py     # Cross-fitted LightGBM first-stage matcher
    ├── predict.py           # Inference, decision rule application, and TSV export
    ├── ce_prep.py           # Hard-pair selection and tokenization for cross-encoders
    ├── ce_train.py          # Cross-fitted XLM-RoBERTa cross-encoder training/inference
    ├── mlm_adapt.py         # Unlabeled language-adaptive MLM pretraining
    ├── ce_stitch.py         # Replaces unlabeled-country CE scores with adapted model mean
    ├── stack.py             # Second-stage collective LightGBM matcher
    ├── tune_decision.py     # OOF macro F0.5 threshold tuning
    ├── decide.py            # Decision rule and exclusivity enforcement
    └── write_sub.py         # Standalone submission writer from scored parquet tables
```

*(Experimental/ablation utilities such as `add_swap.py`, `swap_prior.py`, `segment.py`, `stack_pl.py`, `synth_distractors.py`, and `rethreshold.py` are also included in `src/`.)*

---

## Reproducing the Pipeline

### Requirements

- **OS / Python:** Linux x86-64, Python 3.12.4
- **CPU stages (1, 2, 4, 6):** 16+ cores, ~180 GB RAM
- **GPU stages (3, 5):** 1–2 GPUs with >= 40 GB VRAM each (originally run on 2× A100 80 GB)
- **Disk:** ~150 GB scratch space (`RUN_DIR`)
- **Data:** Challenge dataset directory containing `train/` and `test/` TSV files (not included in this repository)

### Setup & Run

```bash
# Install dependencies (CUDA 12.6 PyTorch build)
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r requirements.txt

# Configure paths
export BER_DATA_DIR=/path/to/dataset
export RUN_DIR=/path/to/scratch/entity_resolution
export HF_DIR=/path/to/local/checkpoints

# Download pretrained Hugging Face backbones
huggingface-cli download FacebookAI/xlm-roberta-large --local-dir "$HF_DIR/xlm-roberta-large"
huggingface-cli download FacebookAI/xlm-roberta-base  --local-dir "$HF_DIR/xlm-roberta-base"

# Run all 6 stages (outputs written to $RUN_DIR/out_v11/)
bash run_pipeline.sh
```

To resume from specific stages:

```bash
STAGES="5 6" bash run_pipeline.sh
```

To validate the final TSVs with the official validator:

```bash
VALIDATOR=/path/to/utils/validate_submission.py STAGES="6" bash run_pipeline.sh
```

### Environment Notes

- Global random seed is `2026` (`src/config.py`). Minor floating-point variance may occur across different BF16 GPU architectures.
- `run_pipeline.sh` falls back to generating `dicts.json` and `split.parquet` locally via `learn_dicts.py` when precomputed artifacts are absent.
- Challenge data, model weights, intermediate Parquet files, and predictions are excluded from version control.

---

## Team & Attribution

- Built collaboratively as a **group project** for the **Amazon ML Challenge 2026** (Team SuperNova).
- Teammates developed independent iterations of the pipeline and iteratively built on each other's approaches to select and combine the strongest components for the final `v11` submission.

## License & Tech Stack

This pipeline uses [Python](https://www.python.org/), [Polars](https://pola.rs/), [LightGBM](https://github.com/lightgbm-org/LightGBM), [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz), [PyTorch](https://pytorch.org/), and [Hugging Face Transformers](https://huggingface.co/docs/transformers/). Pretrained XLM-RoBERTa checkpoints are distributed under the MIT license.
