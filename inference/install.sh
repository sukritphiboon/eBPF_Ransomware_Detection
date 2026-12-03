#!/usr/bin/env bash
# TRACE Installation Script
# Installs the TRACE ransomware detection dashboard on Ubuntu.
#
# Usage: sudo ./install.sh

set -euo pipefail

INSTALL_DIR="/opt/trace"
VENV_DIR="${INSTALL_DIR}/venv"
CONFIG_FILE="/etc/trace/trace.yaml"
LOG_DIR="/var/log/trace"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "[INSTALL] TRACE Ransomware Detection System"
echo "[INSTALL] Source: ${SCRIPT_DIR}"
echo "[INSTALL] Target: ${INSTALL_DIR}"
echo ""

# 1. Check root
if [ "$(id -u)" -ne 0 ]; then
    echo "[ERR] Must run as root: sudo ./install.sh"
    exit 1
fi

# 2. Install system packages
echo "[INSTALL] Installing system packages..."
apt-get update -qq
apt-get install -y -qq python3-bpfcc python3-venv python3-pip > /dev/null

# 3. Create directories
echo "[INSTALL] Creating directories..."
mkdir -p "${INSTALL_DIR}/models" "${INSTALL_DIR}/static" "${LOG_DIR}" "$(dirname ${CONFIG_FILE})"

# 4. Copy inference code
echo "[INSTALL] Copying TRACE files..."
for f in trace_dashboard.py trace_realtime.py bpf_program.py tokenizer.py \
         model_loader.py pid_state.py alert.py dashboard_state.py \
         web_server.py __init__.py; do
    if [ -f "${SCRIPT_DIR}/${f}" ]; then
        cp "${SCRIPT_DIR}/${f}" "${INSTALL_DIR}/${f}"
    fi
done

# Copy static files (React build)
if [ -d "${SCRIPT_DIR}/static/dist" ]; then
    cp -r "${SCRIPT_DIR}/static/dist" "${INSTALL_DIR}/static/"
    echo "[INSTALL] Dashboard UI copied"
else
    echo "[WARN] No static/dist found -- build frontend first: cd frontend && npm run build"
fi

# 5. Copy model checkpoint
if [ -f "${SCRIPT_DIR}/../models/best_clear_ulstm.pth" ]; then
    cp "${SCRIPT_DIR}/../models/best_clear_ulstm.pth" "${INSTALL_DIR}/models/"
    echo "[INSTALL] Model checkpoint copied"
elif [ -f "${SCRIPT_DIR}/models/best_clear_ulstm.pth" ]; then
    cp "${SCRIPT_DIR}/models/best_clear_ulstm.pth" "${INSTALL_DIR}/models/"
    echo "[INSTALL] Model checkpoint copied"
else
    echo "[WARN] Model not found -- copy best_clear_ulstm.pth to ${INSTALL_DIR}/models/ manually"
fi

# 6. Create venv + install Python deps
echo "[INSTALL] Setting up Python virtual environment..."
if [ ! -d "${VENV_DIR}" ]; then
    python3 -m venv --system-site-packages "${VENV_DIR}"
fi
"${VENV_DIR}/bin/pip" install -q --upgrade pip
"${VENV_DIR}/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cpu
"${VENV_DIR}/bin/pip" install -q flask flask-sock pyyaml
echo "[INSTALL] Python packages installed"

# 7. Install default config
if [ ! -f "${CONFIG_FILE}" ]; then
    if [ -f "${SCRIPT_DIR}/trace.yaml" ]; then
        cp "${SCRIPT_DIR}/trace.yaml" "${CONFIG_FILE}"
        # Update checkpoint path to installed location
        sed -i "s|models/best_clear_ulstm.pth|${INSTALL_DIR}/models/best_clear_ulstm.pth|g" "${CONFIG_FILE}"
        echo "[INSTALL] Config: ${CONFIG_FILE}"
    fi
else
    echo "[INSTALL] Config already exists: ${CONFIG_FILE} (not overwritten)"
fi

# 8. Install systemd service
if [ -f "${SCRIPT_DIR}/trace.service" ]; then
    cp "${SCRIPT_DIR}/trace.service" /etc/systemd/system/trace.service
    systemctl daemon-reload
    systemctl enable trace.service
    echo "[INSTALL] systemd service installed and enabled"
fi

echo ""
echo "[INSTALL] Done!"
echo ""
echo "  Edit config:  sudo nano ${CONFIG_FILE}"
echo "  Start:        sudo systemctl start trace"
echo "  Status:       sudo systemctl status trace"
echo "  Logs:         sudo journalctl -u trace -f"
echo "  Dashboard:    http://$(hostname -I | awk '{print $1}'):8842"
echo ""
