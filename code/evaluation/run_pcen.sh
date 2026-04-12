#!/bin/bash
# 1) Extract PCEN features  2) Train CRNN + CNN14  3) Auto shutdown
PY=/mnt/data/envs/miniconda/envs/sed312/bin/python
CODE=/mnt/data/1.code
LOG=/mnt/data/2.logs/pcen_run.log

echo "==============================" | tee -a $LOG
echo "PCEN experiment started: $(date)" | tee -a $LOG
echo "==============================" | tee -a $LOG

# Step 1: Extract PCEN features
echo "[Step 1] Extracting PCEN features..." | tee -a $LOG
$PY $CODE/3.preprocess/extract_features_pcen.py 2>&1 | tee -a $LOG

# Step 2: CRNN + PCEN
echo "[Step 2] Training CRNN + PCEN" | tee -a $LOG
$PY $CODE/6.evaluation/train_pcen.py --model crnn 2>&1 | tee -a $LOG

# Step 3: CNN14 + PCEN
echo "[Step 3] Training CNN14 + PCEN" | tee -a $LOG
$PY $CODE/6.evaluation/train_pcen.py --model cnn14 2>&1 | tee -a $LOG

echo "==============================" | tee -a $LOG
echo "All done: $(date)" | tee -a $LOG
echo "Shutting down VM..." | tee -a $LOG

sudo shutdown -h now
