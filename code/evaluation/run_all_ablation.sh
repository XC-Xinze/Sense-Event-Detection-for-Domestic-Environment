#!/bin/bash
# Run all ablation experiments, auto shutdown when done
PY=/mnt/data/envs/miniconda/envs/sed312/bin/python
SCRIPT=/mnt/data/1.code/6.evaluation/train_ablation.py
COMPARE=/mnt/data/1.code/6.evaluation/compare.py
LOG=/mnt/data/2.logs/ablation_run.log

echo "==============================" | tee -a $LOG
echo "Ablation experiments started: $(date)" | tee -a $LOG
echo "==============================" | tee -a $LOG

echo "[1/4] CRNN + mel" | tee -a $LOG
$PY $SCRIPT --model crnn --channels mel 2>&1 | tee -a $LOG

echo "[2/4] CRNN + greenwood" | tee -a $LOG
$PY $SCRIPT --model crnn --channels greenwood 2>&1 | tee -a $LOG

echo "[3/4] CNN14 + mel" | tee -a $LOG
$PY $SCRIPT --model cnn14 --channels mel 2>&1 | tee -a $LOG

echo "[4/4] CNN14 + greenwood" | tee -a $LOG
$PY $SCRIPT --model cnn14 --channels greenwood 2>&1 | tee -a $LOG

echo "==============================" | tee -a $LOG
echo "Running comparison..." | tee -a $LOG
$PY $COMPARE 2>&1 | tee -a $LOG

echo "==============================" | tee -a $LOG
echo "All done: $(date)" | tee -a $LOG
echo "Shutting down VM..." | tee -a $LOG

sudo shutdown -h now
