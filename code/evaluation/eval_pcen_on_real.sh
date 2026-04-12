#!/bin/bash
# Evaluate PCEN models on REAL eval set
# Results saved to results_real/ with pcen suffix (won't overwrite previous results)
PY=/mnt/data/envs/miniconda/envs/sed312/bin/python
EVAL_SCRIPT=/mnt/data/1.code/6.evaluation/evaluate.py
EVAL_FEAT=/mnt/data/3.datasets/0.Desed_synt/features_pcen_128/audio/eval/public
EVAL_TSV=/mnt/data/0.origin_data/0.DESED/metadata/eval/public.tsv
RESULT_DIR=/mnt/data/1.code/6.evaluation/results_real

echo "=========================================="
echo "Evaluating PCEN models on REAL eval set"
echo "=========================================="

# CRNN PCEN
echo "[1/2] CRNN PCEN"
$PY $EVAL_SCRIPT --model crnn --channels mel --checkpoint /mnt/data/2.logs/crnn_pcen/best_model.pt \
  --eval_feature_dir $EVAL_FEAT --eval_tsv $EVAL_TSV --output_dir $RESULT_DIR 2>&1 | tee -a $RESULT_DIR/eval_pcen.log

# Rename result files (evaluate.py saves as crnn_mel, rename to crnn_pcen)
mv $RESULT_DIR/crnn_mel_eval_results.json $RESULT_DIR/crnn_pcen_eval_results.json 2>/dev/null

# CNN14 PCEN
echo "[2/2] CNN14 PCEN"
$PY $EVAL_SCRIPT --model cnn14 --channels mel --checkpoint /mnt/data/2.logs/cnn14_pcen/best_model.pt \
  --eval_feature_dir $EVAL_FEAT --eval_tsv $EVAL_TSV --output_dir $RESULT_DIR 2>&1 | tee -a $RESULT_DIR/eval_pcen.log

mv $RESULT_DIR/cnn14_mel_eval_results.json $RESULT_DIR/cnn14_pcen_eval_results.json 2>/dev/null

echo "=========================================="
echo "PCEN evaluation done: $(date)"
echo "=========================================="

# Generate comparison plots for all experiments (saved to figures_all/)
echo "Generating comparison plots..."
$PY /mnt/data/1.code/6.evaluation/compare_all.py 2>&1

echo "All done."
