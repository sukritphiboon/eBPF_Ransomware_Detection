# deploy.ps1
# Deploy TRACE files to VM via SCP + restart service
# Usage: .\deploy.ps1

$VM_USER = "nattatiya"
$VM_HOST = "127.0.0.1"
$VM_PORT = "2222"
$SRC_DIR = "D:\MyProject\inference"

Write-Host "[DEPLOY] Copying Python files..." -ForegroundColor Cyan
scp -P $VM_PORT `
    "$SRC_DIR\dashboard_state.py" `
    "$SRC_DIR\trace_dashboard.py" `
    "$SRC_DIR\trace_realtime.py" `
    "$SRC_DIR\alert.py" `
    "$SRC_DIR\web_server.py" `
    "$SRC_DIR\heuristics.py" `
    "$SRC_DIR\pid_state.py" `
    "$SRC_DIR\model_loader.py" `
    "$SRC_DIR\tokenizer.py" `
    "$SRC_DIR\bpf_program.py" `
    "$SRC_DIR\__init__.py" `
    "$SRC_DIR\trace.yaml" `
    "${VM_USER}@${VM_HOST}:/tmp/"

Write-Host "[DEPLOY] Preparing VM directories..." -ForegroundColor Cyan
ssh -p $VM_PORT "${VM_USER}@${VM_HOST}" "mkdir -p /tmp/trace_dist"

Write-Host "[DEPLOY] Copying React build..." -ForegroundColor Cyan
scp -P $VM_PORT -r "$SRC_DIR\static\dist\" "${VM_USER}@${VM_HOST}:/tmp/trace_dist/"

Write-Host "[DEPLOY] Installing on VM (enter sudo password once)..." -ForegroundColor Cyan
ssh -t -p $VM_PORT "${VM_USER}@${VM_HOST}" "sudo cp /tmp/dashboard_state.py /tmp/trace_dashboard.py /tmp/trace_realtime.py /tmp/alert.py /tmp/web_server.py /tmp/heuristics.py /tmp/pid_state.py /tmp/model_loader.py /tmp/tokenizer.py /tmp/bpf_program.py /tmp/__init__.py /opt/trace/ && sudo cp /tmp/trace.yaml /etc/trace/trace.yaml && sudo rm -rf /opt/trace/static/dist && sudo cp -r /tmp/trace_dist/dist /opt/trace/static/ && sudo systemctl daemon-reload && sudo systemctl restart trace && sudo systemctl status trace --no-pager -l"

Write-Host "[DEPLOY] Done!" -ForegroundColor Green
