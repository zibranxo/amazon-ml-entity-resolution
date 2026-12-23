#!/bin/bash
# End-to-end reproduction of the final submission (v11), in the exact order it was built on the
# IIT Delhi HPC.
#
# Required environment:
#   BER_DATA_DIR  challenge dataset folder containing train/ and test/
#   RUN_DIR       empty scratch folder (~150 GB) for intermediate files, models and outputs
#   HF_DIR        folder with the Hugging Face checkpoints  xlm-roberta-base/  and  xlm-roberta-large/
#                 (MIT licence; download once: huggingface-cli download FacebookAI/xlm-roberta-large ...)
# Optional:
#   VALIDATOR     path to the official utils/validate_submission.py
#   STAGES        subset of stages to run, e.g. "5 6" (default: all)
#
# Stages 1, 2, 4, 6 are CPU (16+ cores, 180 GB RAM); stages 3 and 5 need one or two >= 40 GB GPUs.
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
: "${BER_DATA_DIR:?set BER_DATA_DIR}" "${RUN_DIR:?set RUN_DIR}" "${HF_DIR:?set HF_DIR}"
STAGES=${STAGES:-"1 2 3 4 5 6"}
export PYTHONIOENCODING=utf-8 TOKENIZERS_PARALLELISM=true
NGPU=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 0)
cd "$HERE/src"
run() { echo "=== $(date +%T) $*"; python "$@"; }
want() { [[ " $STAGES " == *" $1 "* ]]; }
link() { for f in "${@:2}"; do ln -sfn "$(readlink -f "$f")" "$1/$(basename "$f")"; done; }
W=$RUN_DIR/work W6=$RUN_DIR/work_v6 WCE=$RUN_DIR/work_ce5 W10=$RUN_DIR/work_v10 W11=$RUN_DIR/work_v11
mkdir -p "$W" "$W6" "$WCE" "$W10" "$W11"

# ---- Stage 1: normalisation, blocking, base matcher (mA, mB), base second stage, test candidates
if want 1; then
  export BER_WORK_DIR=$W BER_OUT_DIR=$RUN_DIR/out_base
  if [[ -f "$HERE/artifacts/dicts.json" && -f "$HERE/artifacts/split.parquet" ]]; then
    cp "$HERE/artifacts/dicts.json" "$HERE/artifacts/split.parquet" "$W/"
  else
    run learn_dicts.py
  fi
  run prepare.py train; run retrieval.py train; run build_pairs.py train
  run train_matcher.py fit mA 1,2 0; run train_matcher.py oof mA 0,3,4
  run train_matcher.py fit mB 3,4 0; run train_matcher.py oof mB 1,2
  run train_matcher.py eval 0,1,2,3,4
  run stack.py cv 1.0; run stack.py fit 1.0
  run tune_decision.py --pred oof2.parquet --col p2 --dup 0
  run prepare.py test; run retrieval.py test; run build_pairs.py test
  run predict.py mA,mB                                   # first-stage scores for alias induction
  run induce_comp_map.py test                            # label-free test address aliases
  run prepare.py test "$W/test_comp_map_extra.json"; run retrieval.py test; run build_pairs.py test
  run predict.py mA,mB --stack
fi

# ---- Stage 2: extra number features (v6) and five cross-fitted first-stage models m0..m4
if want 2; then
  run add_features.py "$W" "$W6"
  link "$W6" "$W"/{train_norm,test_norm,train_gt_rid,split}.parquet "$W/dicts.json"
  export BER_WORK_DIR=$W6 BER_V6=1 BER_OUT_DIR=$RUN_DIR/out_v6
  for k in 0 1 2 3 4; do
    es=$(( (k + 1) % 5 )); tr=$(for j in 0 1 2 3 4; do [ $j != $k ] && [ $j != $es ] && echo -n "$j,"; done; true); tr=${tr%,}
    run train_matcher.py fit m$k "$tr" $es; run train_matcher.py oof m$k $k
  done
  run train_matcher.py eval 0,1,2,3,4
  run stack.py cv 1.0; run stack.py fit 1.0
  run tune_decision.py --pred oof2.parquet --col p2 --dup 0
  run predict.py m0,m1,m2,m3,m4 --stack                  # writes test_scored.parquet used by stage 3
  unset BER_V6
fi

# ---- Stage 3 (GPU): cross-encoder data (hard pairs) and five xlm-roberta-large cross-encoders L0..L4
if want 3; then
  link "$WCE" "$W6"/oof_f*.parquet "$W6/test_scored.parquet" "$W"/{train_norm,test_norm,split,train_gt_rid}.parquet "$W/dicts.json"
  export BER_WORK_DIR=$WCE CE_EASY_FRAC=0.06
  run ce_prep.py "$HF_DIR/xlm-roberta-base"             # tokenizer only (same vocabulary as -large)
  export CE_LR=1e-5 CE_BATCH=128
  ce() { k=$2; tr=$(for j in 0 1 2 3 4; do [ $j != $k ] && echo -n "$j,"; done; true)
         CUDA_VISIBLE_DEVICES=$1 python ce_train.py "$HF_DIR/xlm-roberta-large" L$k "${tr%,}" $k 2; }
  if [ "$NGPU" -ge 2 ]; then (for k in 0 2 4; do ce 0 $k; done) & (for k in 1 3; do ce 1 $k; done) & wait
  else for k in 0 1 2 3 4; do ce 0 $k; done; fi
fi

# ---- Stage 4: second stage with the cross-encoder score (v10)
if want 4; then
  link "$W10" "$W6"/train_pairs_f*.parquet "$W6"/test_pairs_part*.parquet "$W6"/oof_f*.parquet "$W6"/m[0-4].txt \
       "$WCE"/ce_L*_oof.parquet "$WCE"/ce_L*_test.parquet \
       "$W"/{train_norm,test_norm,train_gt_rid,split,train_cand,test_cand}.parquet "$W/dicts.json"
  export BER_WORK_DIR=$W10 BER_V6=1 BER_CE=L0,L1,L2,L3,L4 BER_OUT_DIR=$RUN_DIR/out_v10
  run stack.py cv 1.0; run stack.py fit 1.0
  run tune_decision.py --pred oof2.parquet --col p2 --dup 0
  run predict.py m0,m1,m2,m3,m4 --stack                  # v10 submission (leaderboard 0.988731)
  unset BER_V6 BER_CE
fi

# ---- Stage 5 (GPU): French language-adaptive MLM pretraining + two cross-encoders from it
if want 5; then
  CUDA_VISIBLE_DEVICES=0 run mlm_adapt.py "$HF_DIR/xlm-roberta-large" "$RUN_DIR/xlmr-large-fr" 1
  export BER_WORK_DIR=$WCE CE_LR=1e-5 CE_BATCH=128
  if [ "$NGPU" -ge 2 ]; then
    CUDA_VISIBLE_DEVICES=0 python ce_train.py "$RUN_DIR/xlmr-large-fr" FR0 1,2,3,4 0 2 &
    CUDA_VISIBLE_DEVICES=1 python ce_train.py "$RUN_DIR/xlmr-large-fr" FR1 0,2,3,4 1 2 & wait
  else
    CUDA_VISIBLE_DEVICES=0 python ce_train.py "$RUN_DIR/xlmr-large-fr" FR0 1,2,3,4 0 2
    CUDA_VISIBLE_DEVICES=0 python ce_train.py "$RUN_DIR/xlmr-large-fr" FR1 0,2,3,4 1 2
  fi
fi

# ---- Stage 6: v11 = v10 with the French cross-encoder scores replaced by the adapted models' mean
if want 6; then
  for f in "$W10"/*; do b=$(basename "$f"); case $b in ce_*_test.parquet|test_scored*) ;; *) link "$W11" "$f";; esac; done
  export BER_WORK_DIR=$W11 BER_V6=1 BER_CE=L0,L1,L2,L3,L4 BER_OUT_DIR=$RUN_DIR/out_v11
  run ce_stitch.py "$WCE" "$W11" L0,L1,L2,L3,L4 FR0,FR1
  run predict.py m0,m1,m2,m3,m4 --stack                  # final submission TSVs
  if [ -n "$VALIDATOR" ]; then
    python "$VALIDATOR" --matching "$BER_OUT_DIR/matching_results.tsv" --candidate "$BER_OUT_DIR/candidate_pairs.tsv" --test-dir "$BER_DATA_DIR/test"
  fi
fi
echo PIPELINE_DONE
