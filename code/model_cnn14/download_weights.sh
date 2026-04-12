#!/bin/bash
# Download CNN14 pretrained weights from PANNs (Zenodo)
# Trained on AudioSet (~2M clips, 527 classes)

SAVE_DIR="/mnt/data/1.code/5.model_cnn14"
FILE="Cnn14_mAP=0.431.pth"
URL="https://zenodo.org/record/3987831/files/${FILE}?download=true"

if [ -f "${SAVE_DIR}/${FILE}" ]; then
    echo "Pretrained weights already exist: ${SAVE_DIR}/${FILE}"
    echo "Size: $(du -h "${SAVE_DIR}/${FILE}" | cut -f1)"
    exit 0
fi

echo "Downloading CNN14 pretrained weights (~300MB)..."
wget -O "${SAVE_DIR}/${FILE}" "${URL}"

if [ $? -eq 0 ]; then
    echo "Download complete: ${SAVE_DIR}/${FILE}"
    echo "Size: $(du -h "${SAVE_DIR}/${FILE}" | cut -f1)"
else
    echo "Download failed!"
    exit 1
fi
