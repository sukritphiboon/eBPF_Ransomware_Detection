#!/usr/bin/env bash
# io_rate_test.sh — Verify TRACE I/O Rate monitoring accuracy
# Creates known write + read workloads and checks dashboard values
#
# Usage: sudo bash io_rate_test.sh

set -euo pipefail

echo "============================================================"
echo "  TRACE I/O Rate Verification Test"
echo "============================================================"

# ── Step 1: Baseline ──
echo "[1/4] Baseline (5s idle)..."
sleep 5
BASE=$(curl -s http://localhost:8842/api/status 2>/dev/null | python3 -c "
import sys,json; d=json.load(sys.stdin)
t=d['timeline'][-1] if d['timeline'] else {}
print(f\"write={t.get('write_kbps',0)} read={t.get('read_kbps',0)}\")
")
echo "  Baseline: ${BASE}"

# ── Step 2: Write test (dd 50MB) ──
echo "[2/4] Write test: dd 50MB to /tmp..."
# Write to real disk (not tmpfs) with small blocks for sustained I/O
dd if=/dev/zero of=/home/nattatiya/io_rate_test.bin bs=4K count=50000 conv=fdatasync 2>/dev/null &
DD_PID=$!
sleep 2
WRITE=$(curl -s http://localhost:8842/api/status 2>/dev/null | python3 -c "
import sys,json; d=json.load(sys.stdin)
t=d['timeline'][-1] if d['timeline'] else {}
print(f\"write_kbps={t.get('write_kbps',0)} writer_pid={t.get('top_writer_pid','N/A')} writer={t.get('top_writer_comm','N/A')}\")
")
wait $DD_PID 2>/dev/null || true
echo "  During write: ${WRITE}"

# ── Step 3: Read test (cat 50MB) ──
echo "[3/4] Read test: dd read 50MB from /tmp..."
dd if=/home/nattatiya/io_rate_test.bin of=/dev/null bs=4K 2>/dev/null &
CAT_PID=$!
sleep 3
READ=$(curl -s http://localhost:8842/api/status 2>/dev/null | python3 -c "
import sys,json; d=json.load(sys.stdin)
t=d['timeline'][-1] if d['timeline'] else {}
print(f\"read_kbps={t.get('read_kbps',0)} reader_pid={t.get('top_reader_pid','N/A')} reader={t.get('top_reader_comm','N/A')}\")
")
wait $CAT_PID 2>/dev/null || true
echo "  During read: ${READ}"

# ── Step 4: Cleanup ──
echo "[4/4] Cleanup..."
rm -f /home/nattatiya/io_rate_test.bin

echo ""
echo "============================================================"
echo "  RESULTS"
echo "============================================================"
echo "  Baseline: ${BASE}"
echo "  Write:    ${WRITE}"
echo "  Read:     ${READ}"
echo "============================================================"
echo ""
echo "Verify:"
echo "  - Write KB/s should spike during step 2 (dd)"
echo "  - Read KB/s should spike during step 3 (cat)"
echo "  - PID should match dd/cat process"
echo "  - Baseline should be near zero"
