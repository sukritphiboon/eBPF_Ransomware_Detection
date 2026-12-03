#!/usr/bin/env bash
# mixed_workload_test.sh — Mixed Workload Testing for TRACE
# Tests ransomware detection under different benign I/O loads
#
# Usage: sudo bash mixed_workload_test.sh [none|light|medium|heavy]
#
# Prerequisites: fio (sudo apt install fio -y)
# Must run TRACE service first: sudo systemctl start trace

set -euo pipefail

LEVEL="${1:-none}"
WORK_DIR="/home/nattatiya/work"
MALWARE_ZIP="/media/nattatiya/512GB/Ransomware/BlackBasta/0d6c3de5aebbbe85939d7588150edf7b7bdc712fceb6a83d79e65b6f79bfc2ef.zip"
TARGET="/media/nattatiya/512GB/Benign/data/Set1"
PASSWORD="infected"
ALERT_LOG="/var/log/trace/alerts.jsonl"
RESULT_FILE="/tmp/mixed_test_${LEVEL}_$(date +%Y%m%d_%H%M%S).json"

echo "============================================================"
echo "  TRACE Mixed Workload Test: ${LEVEL}"
echo "============================================================"

# ── Step 1: Clear alerts ──
echo "[1/6] Clearing alerts..."
truncate -s 0 "${ALERT_LOG}" 2>/dev/null || true
systemctl restart trace
sleep 5

# ── Step 2: Start benign workload ──
BG_PIDS=""
echo "[2/6] Starting benign workload: ${LEVEL}"

case "${LEVEL}" in
    none)
        echo "  No background workload"
        ;;
    light)
        echo "  dd: sequential write 200MB"
        dd if=/dev/urandom of=/tmp/bg_light.bin bs=4K count=50000 2>/dev/null &
        BG_PIDS="$!"
        ;;
    medium)
        echo "  fio: random R/W 1GB, 4 jobs"
        fio --name=bg_medium --rw=randrw --bs=4k --size=1G --runtime=300 \
            --numjobs=4 --directory=/tmp --output=/dev/null 2>/dev/null &
        BG_PIDS="$!"
        ;;
    heavy)
        echo "  fio + find + cp -r (heavy I/O)"
        fio --name=bg_heavy --rw=randrw --bs=4k --size=1G --runtime=300 \
            --numjobs=4 --directory=/tmp --output=/dev/null 2>/dev/null &
        BG_PIDS="$!"
        find /media/nattatiya/512GB -type f -exec md5sum {} + > /dev/null 2>&1 &
        BG_PIDS="${BG_PIDS} $!"
        cp -r /usr/share/doc /tmp/doc_heavy_copy 2>/dev/null &
        BG_PIDS="${BG_PIDS} $!"
        ;;
    *)
        echo "[ERR] Unknown level: ${LEVEL} (use: none|light|medium|heavy)"
        exit 1
        ;;
esac

# Wait for benign workload to stabilize
echo "[3/6] Waiting 10s for workload to stabilize..."
sleep 10

# Capture pre-ransomware stats
PRE_EVENTS=$(curl -s http://localhost:8842/api/status 2>/dev/null | python3 -c "import sys,json; print(json.load(sys.stdin).get('total_events',0))" 2>/dev/null || echo "0")
PRE_LOST=$(curl -s http://localhost:8842/api/status 2>/dev/null | python3 -c "import sys,json; print(json.load(sys.stdin).get('lost_events',0))" 2>/dev/null || echo "0")
echo "  Pre-ransomware: events=${PRE_EVENTS}, lost=${PRE_LOST}"

# ── Step 3: Run BlackBasta ──
echo "[4/6] Running BlackBasta..."
cd "${WORK_DIR}"

# Extract if needed
if [ ! -f "${WORK_DIR}/0d6c3de5aebbbe85939d7588150edf7b7bdc712fceb6a83d79e65b6f79bfc2ef.elf" ]; then
    cp "${MALWARE_ZIP}" "${WORK_DIR}/"
    7z x -o"${WORK_DIR}" -p"${PASSWORD}" -y "$(basename ${MALWARE_ZIP})" > /dev/null 2>&1
fi

ELF="${WORK_DIR}/0d6c3de5aebbbe85939d7588150edf7b7bdc712fceb6a83d79e65b6f79bfc2ef.elf"
chmod +x "${ELF}"

START_TIME=$(date +%s%N)
nohup "${ELF}" -forcepath "${TARGET}" > /tmp/mw.log 2>&1 &
MW_PID=$!
echo "  BlackBasta PID: ${MW_PID}"

# ── Step 4: Wait for alert ──
echo "[5/6] Waiting for TRACE alert (max 60s)..."
DETECTED=0
for i in $(seq 1 60); do
    if [ -s "${ALERT_LOG}" ]; then
        # Check if ransomware alert (not system process)
        if grep -q "0d6c3de5aebbbe8" "${ALERT_LOG}" 2>/dev/null; then
            DETECTED=1
            END_TIME=$(date +%s%N)
            echo "  [ALERT] Detected at ${i}s!"
            break
        fi
    fi
    sleep 1
done

if [ "${DETECTED}" -eq 0 ]; then
    END_TIME=$(date +%s%N)
    echo "  [MISS] Not detected within 60s!"
fi

# ── Step 5: Collect results ──
echo "[6/6] Collecting results..."

# Kill background workloads
for pid in ${BG_PIDS}; do
    kill "${pid}" 2>/dev/null || true
done
kill "${MW_PID}" 2>/dev/null || true

# Parse alert
ALERT_DATA=$(cat "${ALERT_LOG}" | grep "0d6c3de5aebbbe8" | head -1)

if [ -n "${ALERT_DATA}" ]; then
    ELAPSED=$(echo "${ALERT_DATA}" | python3 -c "import sys,json; print(json.loads(sys.stdin.read()).get('elapsed_sec', -1))")
    WRITE_BYTES=$(echo "${ALERT_DATA}" | python3 -c "import sys,json; print(json.loads(sys.stdin.read()).get('write_bytes', -1))")
    EVENTS=$(echo "${ALERT_DATA}" | python3 -c "import sys,json; print(json.loads(sys.stdin.read()).get('events_processed', -1))")
    FILES_ENC=$(echo "${ALERT_DATA}" | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); print(d.get('summary',{}).get('encrypted', -1))")
else
    ELAPSED=-1
    WRITE_BYTES=-1
    EVENTS=-1
    FILES_ENC=-1
fi

# Post stats
POST_EVENTS=$(curl -s http://localhost:8842/api/status 2>/dev/null | python3 -c "import sys,json; print(json.load(sys.stdin).get('total_events',0))" 2>/dev/null || echo "0")
POST_LOST=$(curl -s http://localhost:8842/api/status 2>/dev/null | python3 -c "import sys,json; print(json.load(sys.stdin).get('lost_events',0))" 2>/dev/null || echo "0")

# Count FP alerts
FP_COUNT=$(grep -v "0d6c3de5aebbbe8" "${ALERT_LOG}" 2>/dev/null | grep -c "quarantine\|kill" || echo "0")

# Save results
cat > "${RESULT_FILE}" << JSONEOF
{
    "test": "mixed_workload",
    "level": "${LEVEL}",
    "timestamp": "$(date -Iseconds)",
    "detected": ${DETECTED},
    "mdr": $([ "${DETECTED}" -eq 1 ] && echo "0.0" || echo "100.0"),
    "elapsed_sec": ${ELAPSED},
    "write_bytes": ${WRITE_BYTES},
    "write_kb": $(python3 -c "print(round(${WRITE_BYTES}/1024, 1))" 2>/dev/null || echo "-1"),
    "events_processed": ${EVENTS},
    "files_encrypted": ${FILES_ENC},
    "fp_count": ${FP_COUNT},
    "total_events": ${POST_EVENTS},
    "lost_events": ${POST_LOST},
    "pre_events": ${PRE_EVENTS},
    "pre_lost": ${PRE_LOST}
}
JSONEOF

echo ""
echo "============================================================"
echo "  RESULTS: ${LEVEL}"
echo "============================================================"
echo "  Detected:        $([ "${DETECTED}" -eq 1 ] && echo 'YES' || echo 'NO')"
echo "  MDR:             $([ "${DETECTED}" -eq 1 ] && echo '0.0%' || echo '100.0%')"
echo "  Elapsed:         ${ELAPSED}s"
echo "  Write at detect: $(python3 -c "print(f'{${WRITE_BYTES}/1024:.1f} KB')" 2>/dev/null || echo 'N/A')"
echo "  Events:          ${EVENTS}"
echo "  Files encrypted: ${FILES_ENC}"
echo "  FP alerts:       ${FP_COUNT}"
echo "  Lost events:     ${POST_LOST}"
echo "  Saved to:        ${RESULT_FILE}"
echo "============================================================"
echo ""
echo "[OK] Test complete. Restore snapshot before next test!"
