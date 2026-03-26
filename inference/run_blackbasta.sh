#!/usr/bin/env bash
# run_blackbasta.sh — Copy, extract, and run BlackBasta for TRACE testing
# Usage: sudo ./run_blackbasta.sh [target_path]

set -euo pipefail

ZIP_SRC="/media/nattatiya/512GB/Ransomware/BlackBasta/0d6c3de5aebbbe85939d7588150edf7b7bdc712fceb6a83d79e65b6f79bfc2ef.zip"
WORK_DIR="/home/nattatiya/work"
TARGET="${1:-/media/nattatiya/512GB/Benign/data/Set1}"
PASSWORD="infected"

echo "[1/4] Copying zip to ${WORK_DIR}..."
cp "${ZIP_SRC}" "${WORK_DIR}/"

echo "[2/4] Extracting..."
cd "${WORK_DIR}"
7z x -o"${WORK_DIR}" -p"${PASSWORD}" -y "$(basename ${ZIP_SRC})"

ELF="${WORK_DIR}/0d6c3de5aebbbe85939d7588150edf7b7bdc712fceb6a83d79e65b6f79bfc2ef.elf"
if [ ! -f "${ELF}" ]; then
    echo "[ERR] ELF not found: ${ELF}"
    ls -la "${WORK_DIR}"/*.elf 2>/dev/null
    exit 1
fi

echo "[3/4] Setting permissions..."
chmod +x "${ELF}"

echo "[4/4] Running BlackBasta -> ${TARGET}"
echo "  Binary: ${ELF}"
echo "  PID will be printed below"
nohup "${ELF}" -forcepath "${TARGET}" > /tmp/mw.log 2>&1 &
echo "  PID: $!"
echo "[OK] BlackBasta running. Check TRACE dashboard for alert."
