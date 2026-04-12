#!/bin/bash
# Evaluate all 6 models on REAL eval set (692 real recordings)
PY=/mnt/data/envs/miniconda/envs/sed312/bin/python
EVAL_SCRIPT=/mnt/data/1.code/6.evaluation/evaluate.py
EVAL_FEAT=/mnt/data/3.datasets/0.Desed_synt/features_dual_128/audio/eval/public
EVAL_TSV=/mnt/data/0.origin_data/0.DESED/metadata/eval/public.tsv
RESULT_DIR=/mnt/data/1.code/6.evaluation/results_real

mkdir -p $RESULT_DIR

echo "=========================================="
echo "Evaluating all models on REAL audio eval set"
echo "=========================================="

# CRNN dual
echo "[1/6] CRNN dual"
$PY $EVAL_SCRIPT --model crnn --channels dual --checkpoint /mnt/data/2.logs/crnn_baseline/best_model.pt \
  --eval_feature_dir $EVAL_FEAT --eval_tsv $EVAL_TSV --output_dir $RESULT_DIR 2>&1 | tee -a $RESULT_DIR/eval.log

# CNN14 dual
echo "[2/6] CNN14 dual"
$PY $EVAL_SCRIPT --model cnn14 --channels dual --checkpoint /mnt/data/2.logs/cnn14_baseline/best_model.pt \
  --eval_feature_dir $EVAL_FEAT --eval_tsv $EVAL_TSV --output_dir $RESULT_DIR 2>&1 | tee -a $RESULT_DIR/eval.log

# CRNN mel
echo "[3/6] CRNN mel"
$PY $EVAL_SCRIPT --model crnn --channels mel --checkpoint /mnt/data/2.logs/crnn_mel/best_model.pt \
  --eval_feature_dir $EVAL_FEAT --eval_tsv $EVAL_TSV --output_dir $RESULT_DIR 2>&1 | tee -a $RESULT_DIR/eval.log

# CRNN greenwood
echo "[4/6] CRNN greenwood"
$PY $EVAL_SCRIPT --model crnn --channels greenwood --checkpoint /mnt/data/2.logs/crnn_greenwood/best_model.pt \
  --eval_feature_dir $EVAL_FEAT --eval_tsv $EVAL_TSV --output_dir $RESULT_DIR 2>&1 | tee -a $RESULT_DIR/eval.log

# CNN14 mel
echo "[5/6] CNN14 mel"
$PY $EVAL_SCRIPT --model cnn14 --channels mel --checkpoint /mnt/data/2.logs/cnn14_mel/best_model.pt \
  --eval_feature_dir $EVAL_FEAT --eval_tsv $EVAL_TSV --output_dir $RESULT_DIR 2>&1 | tee -a $RESULT_DIR/eval.log

# CNN14 greenwood
echo "[6/6] CNN14 greenwood"
$PY $EVAL_SCRIPT --model cnn14 --channels greenwood --checkpoint /mnt/data/2.logs/cnn14_greenwood/best_model.pt \
  --eval_feature_dir $EVAL_FEAT --eval_tsv $EVAL_TSV --output_dir $RESULT_DIR 2>&1 | tee -a $RESULT_DIR/eval.log

echo "=========================================="
echo "All evaluations done: $(date)"
echo "=========================================="
