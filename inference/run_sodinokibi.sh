#!/usr/bin/env bash
# run_sodinokibi.sh — Copy, extract, and run Sodinokibi for TRACE testing
# Usage: sudo bash ~/run_sodinokibi.sh [target_path]

set -euo pipefail

ZIP_SRC="/media/nattatiya/512GB/Ransomware/Sodinokibi/f864922f947a6bb7d894245b53795b54b9378c0f7633c521240488e86f60c2c5.zip"
WORK_DIR="/home/nattatiya/work"
TARGET="${1:-/media/nattatiya/512GB/Benign/data/Set1}"
PASSWORD="infected"

echo "[1/4] Copying zip to ${WORK_DIR}..."
cp "${ZIP_SRC}" "${WORK_DIR}/"

echo "[2/4] Extracting..."
cd "${WORK_DIR}"
7z x -o"${WORK_DIR}" -p"${PASSWORD}" -y "$(basename ${ZIP_SRC})"

ELF=$(find "${WORK_DIR}" -name "f864922f947a6bb7*" -type f ! -name "*.zip" | head -1)
if [ -z "${ELF}" ]; then
    echo "[ERR] Binary not found. Files in work dir:"
    ls -la "${WORK_DIR}"/f864*
    exit 1
fi

echo "[3/4] Setting permissions..."
chmod +x "${ELF}"

echo "[4/4] Running Sodinokibi -> ${TARGET}"
echo "  Binary: ${ELF}"
nohup "${ELF}" --path "${TARGET}" > /tmp/mw.log 2>&1 &
echo "  PID: $!"
echo "[OK] Sodinokibi running. Check TRACE dashboard for alert."
