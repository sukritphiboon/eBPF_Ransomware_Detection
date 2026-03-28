#!/usr/bin/env bash
# rsync_test.sh — Test TRACE false positive behavior with rsync
# Verifies that rsync (legitimate backup tool) does NOT trigger alerts
#
# Usage: sudo bash rsync_test.sh
#
# Must run TRACE service first: sudo systemctl start trace

set -euo pipefail

ALERT_LOG="/var/log/trace/alerts.jsonl"
SRC="/usr/share/doc"
DST="/tmp/rsync_test_$(date +%Y%m%d_%H%M%S)"
RESULT_FILE="/tmp/rsync_test_$(date +%Y%m%d_%H%M%S).json"

echo "============================================================"
echo "  TRACE False Positive Test: rsync"
echo "============================================================"

# ── Step 1: Clear alerts ──
echo "[1/5] Clearing alerts..."
truncate -s 0 "${ALERT_LOG}" 2>/dev/null || true
systemctl restart trace
sleep 8

# Capture pre-test alert count
PRE_ALERTS=$(curl -s http://localhost:8842/api/status 2>/dev/null | python3 -c "import sys,json; print(json.load(sys.stdin).get('alert_count',0))" 2>/dev/null || echo "0")
PRE_EVENTS=$(curl -s http://localhost:8842/api/status 2>/dev/null | python3 -c "import sys,json; print(json.load(sys.stdin).get('total_events',0))" 2>/dev/null || echo "0")
echo "  Pre-test: alerts=${PRE_ALERTS}, events=${PRE_EVENTS}"

# ── Step 2: Run rsync (heavy write workload) ──
echo "[2/5] Running rsync: ${SRC} -> ${DST}"
mkdir -p "${DST}"

START_TIME=$(date +%s%N)
rsync -a --progress "${SRC}/" "${DST}/" 2>/dev/null
END_TIME=$(date +%s%N)

ELAPSED=$(python3 -c "print(round((${END_TIME} - ${START_TIME}) / 1e9, 2))")
FILE_COUNT=$(find "${DST}" -type f | wc -l)
TOTAL_SIZE=$(du -sh "${DST}" 2>/dev/null | cut -f1)
echo "  rsync completed: ${FILE_COUNT} files, ${TOTAL_SIZE}, ${ELAPSED}s"

# ── Step 3: Wait for TRACE to process ──
echo "[3/5] Waiting 15s for TRACE to process remaining events..."
sleep 15

# ── Step 4: Check alerts ──
echo "[4/5] Checking for false positive alerts..."
POST_ALERTS=$(curl -s http://localhost:8842/api/status 2>/dev/null | python3 -c "import sys,json; print(json.load(sys.stdin).get('alert_count',0))" 2>/dev/null || echo "0")
POST_EVENTS=$(curl -s http://localhost:8842/api/status 2>/dev/null | python3 -c "import sys,json; print(json.load(sys.stdin).get('total_events',0))" 2>/dev/null || echo "0")
LOST=$(curl -s http://localhost:8842/api/status 2>/dev/null | python3 -c "import sys,json; print(json.load(sys.stdin).get('lost_events',0))" 2>/dev/null || echo "0")

# Check if rsync appears in alerts
RSYNC_ALERTS=0
if [ -s "${ALERT_LOG}" ]; then
    RSYNC_ALERTS=$(grep -c "rsync" "${ALERT_LOG}" 2>/dev/null || echo "0")
fi
NEW_ALERTS=$((POST_ALERTS - PRE_ALERTS))

# ── Step 5: Report results ──
echo "[5/5] Collecting results..."

# Cleanup
rm -rf "${DST}"

FP_STATUS="PASS"
if [ "${RSYNC_ALERTS}" -gt 0 ] || [ "${NEW_ALERTS}" -gt 0 ]; then
    FP_STATUS="FAIL"
fi

cat > "${RESULT_FILE}" << JSONEOF
{
    "test": "rsync_false_positive",
    "timestamp": "$(date -Iseconds)",
    "rsync_files": ${FILE_COUNT},
    "rsync_size": "${TOTAL_SIZE}",
    "rsync_elapsed_sec": ${ELAPSED},
    "pre_alerts": ${PRE_ALERTS},
    "post_alerts": ${POST_ALERTS},
    "new_alerts": ${NEW_ALERTS},
    "rsync_alerts": ${RSYNC_ALERTS},
    "total_events": ${POST_EVENTS},
    "lost_events": ${LOST},
    "fp_status": "${FP_STATUS}"
}
JSONEOF

echo ""
echo "============================================================"
echo "  RESULTS: rsync False Positive Test"
echo "============================================================"
echo "  rsync:       ${FILE_COUNT} files, ${TOTAL_SIZE}, ${ELAPSED}s"
echo "  Events:      ${POST_EVENTS}"
echo "  Lost:        ${LOST}"
echo "  New alerts:  ${NEW_ALERTS}"
echo "  rsync FP:    ${RSYNC_ALERTS}"
echo "  Status:      ${FP_STATUS}"
echo "  Saved to:    ${RESULT_FILE}"
echo "============================================================"

if [ "${FP_STATUS}" = "PASS" ]; then
    echo ""
    echo "[PASS] rsync did NOT trigger any false positive alerts."
else
    echo ""
    echo "[FAIL] rsync triggered ${RSYNC_ALERTS} false positive alert(s)!"
    echo "       Check ${ALERT_LOG} for details."
fi
