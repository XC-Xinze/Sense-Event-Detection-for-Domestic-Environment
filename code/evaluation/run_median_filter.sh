#!/bin/bash
# Tune + evaluate median filter for all 8 models
PY=/mnt/data/envs/miniconda/envs/sed312/bin/python
SCRIPT=/mnt/data/1.code/6.evaluation/median_filter_eval.py
LOG=/mnt/data/1.code/6.evaluation/results_median/median_filter.log

mkdir -p /mnt/data/1.code/6.evaluation/results_median

echo "==========================================" | tee $LOG
echo "Median filter tuning + eval: $(date)" | tee -a $LOG
echo "==========================================" | tee -a $LOG

echo "[1/8] CRNN dual" | tee -a $LOG
$PY $SCRIPT --model crnn --channels dual --checkpoint /mnt/data/2.logs/crnn_baseline/best_model.pt 2>&1 | tee -a $LOG

echo "[2/8] CRNN mel" | tee -a $LOG
$PY $SCRIPT --model crnn --channels mel --checkpoint /mnt/data/2.logs/crnn_mel/best_model.pt 2>&1 | tee -a $LOG

echo "[3/8] CRNN greenwood" | tee -a $LOG
$PY $SCRIPT --model crnn --channels greenwood --checkpoint /mnt/data/2.logs/crnn_greenwood/best_model.pt 2>&1 | tee -a $LOG

echo "[4/8] CRNN pcen" | tee -a $LOG
$PY $SCRIPT --model crnn --channels pcen --checkpoint /mnt/data/2.logs/crnn_pcen/best_model.pt 2>&1 | tee -a $LOG

echo "[5/8] CNN14 dual" | tee -a $LOG
$PY $SCRIPT --model cnn14 --channels dual --checkpoint /mnt/data/2.logs/cnn14_baseline/best_model.pt 2>&1 | tee -a $LOG

echo "[6/8] CNN14 mel" | tee -a $LOG
$PY $SCRIPT --model cnn14 --channels mel --checkpoint /mnt/data/2.logs/cnn14_mel/best_model.pt 2>&1 | tee -a $LOG

echo "[7/8] CNN14 greenwood" | tee -a $LOG
$PY $SCRIPT --model cnn14 --channels greenwood --checkpoint /mnt/data/2.logs/cnn14_greenwood/best_model.pt 2>&1 | tee -a $LOG

echo "[8/8] CNN14 pcen" | tee -a $LOG
$PY $SCRIPT --model cnn14 --channels pcen --checkpoint /mnt/data/2.logs/cnn14_pcen/best_model.pt 2>&1 | tee -a $LOG

echo "==========================================" | tee -a $LOG
echo "All done: $(date)" | tee -a $LOG
echo "==========================================" | tee -a $LOG
