#!/usr/bin/env bash
# io_rate_test_long.sh — 1-minute sustained I/O test
# Usage: sudo bash io_rate_test_long.sh

set -euo pipefail

echo "============================================================"
echo "  TRACE I/O Rate Test (1 minute sustained)"
echo "============================================================"

# Clear state
truncate -s 0 /var/log/trace/alerts.jsonl 2>/dev/null || true
systemctl restart trace
sleep 10

echo "[1/3] Starting sustained write + read (60 seconds)..."

# Sustained write: dd 500MB with small blocks (slow, ~60s)
dd if=/dev/zero of=/home/nattatiya/io_test_write.bin bs=4K count=128000 conv=fdatasync 2>/dev/null &
WRITE_PID=$!

# Sustained read: loop read existing files
(while true; do find /usr/share/doc -type f -exec cat {} + > /dev/null 2>&1; done) &
READ_PID=$!

echo "  Write PID: ${WRITE_PID}, Read PID: ${READ_PID}"
echo ""

# Monitor for 60 seconds
echo "[2/3] Monitoring (12 samples x 5s = 60s)..."
echo ""

for i in $(seq 1 12); do
    sleep 5
    curl -s http://localhost:8842/api/status 2>/dev/null | python3 -c "
import sys, json
d = json.load(sys.stdin)
t = d.get('timeline', [{}])[-1]
dr = d.get('lost_events', 0)
ev = d.get('total_events', 0)
hk = d.get('total_hooked', 0)
print(f'[${i:>2}/12] Write:{t.get(\"write_mbps\",0):>6} MB/s  Read:{t.get(\"read_mbps\",0):>6} MB/s  '
      f'Events:{ev:>8,}  Dropped:{dr:>8,}  '
      f'W_PID={t.get(\"top_writer_pid\",\"-\"):<6} W={t.get(\"top_writer_comm\",\"-\"):<15s}  '
      f'R_PID={t.get(\"top_reader_pid\",\"-\"):<6} R={t.get(\"top_reader_comm\",\"-\")}')
" 2>/dev/null || echo "[${i}/12] API error"
done

# Stop workloads
echo ""
echo "[3/3] Stopping workloads..."
kill ${WRITE_PID} 2>/dev/null || true
kill ${READ_PID} 2>/dev/null || true
wait ${WRITE_PID} 2>/dev/null || true
wait ${READ_PID} 2>/dev/null || true
rm -f /home/nattatiya/io_test_write.bin

# Final summary
echo ""
curl -s http://localhost:8842/api/status 2>/dev/null | python3 -c "
import sys, json
d = json.load(sys.stdin)
print('============================================================')
print('  FINAL SUMMARY')
print('============================================================')
print(f'  Total Events:  {d.get(\"total_events\",0):>12,}')
print(f'  Total Hooked:  {d.get(\"total_hooked\",0):>12,}')
print(f'  Buffer Dropped:{d.get(\"lost_events\",0):>12,}')
print(f'  Alerts:        {d.get(\"alert_count\",0):>12}')
print(f'  FP:            {d.get(\"alert_count\",0):>12}')
dbp = d.get('drop_by_pid', [])
if dbp:
    print('  Drops by PID:')
    for dp in dbp[:5]:
        print(f'    PID={dp[\"pid\"]} {dp[\"comm\"]}: {dp[\"drops\"]:,}')
print('============================================================')
" 2>/dev/null
