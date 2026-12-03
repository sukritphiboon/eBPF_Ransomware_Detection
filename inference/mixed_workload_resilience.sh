#!/usr/bin/env bash
# mixed_workload_resilience.sh — A4 mixed-workload resilience campaign (all levels in one run)
#
# Re-run of the slide-6 "Mixed Workload Resilience" test on the CURRENT merged-dataset
# BlackBasta-LOFO checkpoint (BlackBasta held out), so the numbers are citable in Ch4/Ch5.
#
# Differences vs the original inference/mixed_workload_test.sh (documented for the thesis):
#   - Runs ALL four I/O levels + an rsync FP check in one pass, emitting a single combined
#     JSON (results/vm_test/mixed_workload_resilience.json on the host after pull).
#   - Each level encrypts a DIFFERENT clean target (Set1..Set4) so no snapshot restore is
#     needed between levels (BlackBasta is detected at chunk 0 → only a few files touched).
#   - fio is --time_based (--runtime) with --size=200M written to /media (4.9 GB free),
#     NOT 1 GB to /tmp (/ has only ~400 MB). This preserves the *I/O event RATE* that
#     stresses the eBPF ring buffer (the actual variable under test) while fitting the disk.
#
# Run on the VM:  sudo bash ~/mixed_workload_resilience.sh
set -uo pipefail

MW_HASH="0d6c3de5aebbbe85939d7588150edf7b7bdc712fceb6a83d79e65b6f79bfc2ef"
MALWARE_ZIP="/media/nattatiya/512GB/Ransomware/BlackBasta/${MW_HASH}.zip"
WORK_DIR="/home/nattatiya/work"
PASSWORD="infected"
ALERT_LOG="/var/log/trace/alerts.jsonl"
STATUS_URL="http://localhost:8842/api/status"
FIO_DIR="/media/nattatiya/512GB/fio_scratch"   # on the 4.9 GB-free volume, not /
OUT="/tmp/mixed_workload_resilience.json"
DETECT_WAIT=120  # merged LOFO model ramps to the 0.85 alert in ~54-73s (chunk 19-48); 25s was too short and killed the malware before the alert. Loop breaks early when the alert appears.

mkdir -p "${WORK_DIR}" "${FIO_DIR}"

# Extract malware once.
ELF="${WORK_DIR}/${MW_HASH}.elf"
if [ ! -f "${ELF}" ]; then
    cp "${MALWARE_ZIP}" "${WORK_DIR}/"
    7z x -o"${WORK_DIR}" -p"${PASSWORD}" -y "${WORK_DIR}/$(basename ${MALWARE_ZIP})" >/dev/null 2>&1
fi
chmod +x "${ELF}"

api_get() { curl -s "${STATUS_URL}" 2>/dev/null | python3 -c "import sys,json; print(json.load(sys.stdin).get('$1',0))" 2>/dev/null || echo 0; }

declare -a RESULTS

run_level() {
    local LEVEL="$1" TARGET="$2"
    echo "============================================================"
    echo "  LEVEL=${LEVEL}  TARGET=${TARGET}"
    echo "============================================================"

    # 1. reset detector state
    truncate -s 0 "${ALERT_LOG}" 2>/dev/null || true
    systemctl restart trace
    sleep 5

    # 2. start benign background load (time-based => steady event rate, small footprint)
    local BG_PIDS=""
    case "${LEVEL}" in
        none) : ;;
        light)
            dd if=/dev/urandom of="${FIO_DIR}/bg_light.bin" bs=4K count=50000 \
               oflag=direct 2>/dev/null & BG_PIDS="$!" ;;
        medium)
            fio --name=bg --rw=randrw --bs=4k --size=200M --time_based --runtime=90 \
                --numjobs=4 --directory="${FIO_DIR}" --output=/dev/null 2>/dev/null & BG_PIDS="$!" ;;
        heavy)
            fio --name=bg --rw=randrw --bs=4k --size=200M --time_based --runtime=90 \
                --numjobs=4 --directory="${FIO_DIR}" --output=/dev/null 2>/dev/null & BG_PIDS="$!"
            find /media/nattatiya/512GB/Benign/data/Set5 -type f -exec md5sum {} + >/dev/null 2>&1 & BG_PIDS="${BG_PIDS} $!"
            cp -r /usr/share/doc "${FIO_DIR}/doc_copy" 2>/dev/null & BG_PIDS="${BG_PIDS} $!" ;;
    esac

    sleep 10
    local PRE_LOST; PRE_LOST=$(api_get lost_events)
    local PRE_EV;   PRE_EV=$(api_get total_events)

    # 3. launch BlackBasta against the clean target
    local START_NS; START_NS=$(date +%s%N)
    nohup "${ELF}" -forcepath "${TARGET}" >/tmp/mw_${LEVEL}.log 2>&1 &
    local MW_PID=$!

    # 4. wait for the ransomware alert
    local DET=0 I
    for I in $(seq 1 ${DETECT_WAIT}); do
        if grep -q "${MW_HASH:0:15}" "${ALERT_LOG}" 2>/dev/null; then DET=1; break; fi
        sleep 1
    done

    # 5. stop everything
    kill "${MW_PID}" 2>/dev/null || true
    for p in ${BG_PIDS}; do kill "${p}" 2>/dev/null || true; done
    pkill -f "${MW_HASH}" 2>/dev/null || true
    sleep 2

    # 6. parse the first ransomware alert line
    local LINE; LINE=$(grep "${MW_HASH:0:15}" "${ALERT_LOG}" 2>/dev/null | head -1)
    local EL WB EV FE
    if [ -n "${LINE}" ]; then
        EL=$(echo "${LINE}" | python3 -c "import sys,json;d=json.loads(sys.stdin.read());print(d.get('elapsed_sec',-1))")
        WB=$(echo "${LINE}" | python3 -c "import sys,json;d=json.loads(sys.stdin.read());print(d.get('write_bytes',-1))")
        EV=$(echo "${LINE}" | python3 -c "import sys,json;d=json.loads(sys.stdin.read());print(d.get('events_processed',-1))")
        FE=$(echo "${LINE}" | python3 -c "import sys,json;d=json.loads(sys.stdin.read());print(d.get('summary',{}).get('encrypted',-1))")
    else EL=-1; WB=-1; EV=-1; FE=-1; fi
    local POST_LOST; POST_LOST=$(api_get lost_events)
    local POST_EV;   POST_EV=$(api_get total_events)
    # grep -c prints "0" on no match (exit 1 is harmless in $()); DON'T add `|| echo 0` — that appends a 2nd line and corrupts the JSON.
    local FP; FP=$(grep -v "${MW_HASH:0:15}" "${ALERT_LOG}" 2>/dev/null | grep -c "quarantine\|kill"); FP=${FP:-0}
    local DROPPED=$((POST_LOST - PRE_LOST))

    echo "  detected=${DET} elapsed=${EL}s write_bytes=${WB} files_enc=${FE} fp=${FP} dropped=${DROPPED}"
    RESULTS+=("{\"level\":\"${LEVEL}\",\"target\":\"$(basename ${TARGET})\",\"detected\":${DET},\"mdr\":$([ ${DET} -eq 1 ] && echo 0.0 || echo 100.0),\"elapsed_sec\":${EL},\"write_bytes\":${WB},\"write_kb\":$(python3 -c "print(round(${WB}/1024,1))" 2>/dev/null||echo -1),\"files_encrypted\":${FE},\"fp_count\":${FP},\"dropped_events\":${DROPPED},\"events_during\":$((POST_EV-PRE_EV))}")
}

# ── rsync FP check (benign bulk copy that LOOKS ransomware-ish; must be SUPPRESSED) ──
run_rsync_fp() {
    echo "============================================================"
    echo "  rsync FP check (expect 0 alerts: trusted_name + system_binary)"
    echo "============================================================"
    truncate -s 0 "${ALERT_LOG}" 2>/dev/null || true
    systemctl restart trace; sleep 5
    rsync -a --no-whole-file /usr/share/doc/ "${FIO_DIR}/rsync_dst/" 2>/dev/null || true
    sleep 8
    local FP; FP=$(grep -c "quarantine\|kill" "${ALERT_LOG}" 2>/dev/null); FP=${FP:-0}
    echo "  rsync alerts=${FP} (PASS if 0)"
    RSYNC_FP=${FP}
}

TRACE_YAML="/home/nattatiya/inference/trace.yaml"   # absolute: script runs under sudo (~ would be /root)
echo "### model in use:"; grep -E "checkpoint|threshold|sustained" "${TRACE_YAML}"

run_level none   /media/nattatiya/512GB/Benign/data/Set1
run_level light  /media/nattatiya/512GB/Benign/data/Set2
run_level medium /media/nattatiya/512GB/Benign/data/Set3
run_level heavy  /media/nattatiya/512GB/Benign/data/Set4
run_rsync_fp

# combine
{
  echo "{"
  echo "  \"test\": \"mixed_workload_resilience\","
  echo "  \"model\": \"$(grep checkpoint ${TRACE_YAML} | awk '{print $2}')\","
  echo "  \"alert_config\": \"threshold 0.85 + sustained 3 chunks (deployed)\","
  echo "  \"timestamp\": \"$(date -Iseconds)\","
  echo "  \"rsync_fp_alerts\": ${RSYNC_FP:-(-1)},"
  echo -n "  \"levels\": ["
  local_join=""; for r in "${RESULTS[@]}"; do echo "${local_join}"; echo -n "    ${r}"; local_join=","; done
  echo ""
  echo "  ]"
  echo "}"
} > "${OUT}"

echo ""
echo "[OK] combined results -> ${OUT}"
cat "${OUT}"
