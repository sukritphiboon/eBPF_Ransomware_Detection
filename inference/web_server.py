# web_server.py
# Flask web server for TRACE dashboard.
# Serves React build, REST API, WebSocket events, and kill endpoint.

import json
import os
import queue
import signal
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory


def create_app(dashboard_state, alert_handler=None):
    """Create Flask app with WebSocket support.

    Args:
        dashboard_state: DashboardState instance (shared with eBPF thread).
        alert_handler: AlertHandler instance (for kill API).
    """
    static_dir = Path(__file__).parent / "static" / "dist"
    app = Flask(__name__, static_folder=str(static_dir), static_url_path="")

    # WebSocket client queues (fan-out pattern)
    client_queues = set()
    clients_lock = threading.Lock()

    # ── Static / SPA ─────────────────────────────────────────────────────────

    @app.route("/")
    def index():
        return send_from_directory(str(static_dir), "index.html")

    @app.errorhandler(404)
    def not_found(e):
        # SPA fallback: serve index.html for client-side routing
        index_path = static_dir / "index.html"
        if index_path.exists():
            return send_from_directory(str(static_dir), "index.html")
        return jsonify({"error": "not found"}), 404

    # ── REST API ─────────────────────────────────────────────────────────────

    @app.route("/api/status")
    def api_status():
        """Full dashboard snapshot (JSON)."""
        return jsonify(dashboard_state.snapshot())

    @app.route("/api/alerts")
    def api_alerts():
        """Alert history (JSON)."""
        return jsonify(dashboard_state.get_alerts())

    # ── Runtime whitelist (ignore list) ─────────────────────────────────────
    WHITELIST_FILE = "/var/log/trace/whitelist.txt"

    def _load_whitelist():
        try:
            if os.path.exists(WHITELIST_FILE):
                with open(WHITELIST_FILE, "r") as f:
                    return set(line.strip() for line in f if line.strip())
        except Exception:
            pass
        return set()

    def _save_whitelist(wl):
        try:
            os.makedirs(os.path.dirname(WHITELIST_FILE), exist_ok=True)
            with open(WHITELIST_FILE, "w") as f:
                for name in sorted(wl):
                    f.write(name + "\n")
        except Exception:
            pass

    runtime_whitelist = _load_whitelist()

    @app.route("/api/whitelist", methods=["GET"])
    def api_whitelist_get():
        return jsonify({"whitelist": sorted(runtime_whitelist)})

    @app.route("/api/whitelist/add", methods=["POST"])
    def api_whitelist_add():
        data = request.get_json() or {}
        comm = data.get("comm", "").strip()
        if not comm:
            return jsonify({"status": "error", "message": "comm required"}), 400
        runtime_whitelist.add(comm)
        _save_whitelist(runtime_whitelist)
        # Also add to dashboard_state so callback sees it immediately
        if hasattr(dashboard_state, 'runtime_whitelist'):
            dashboard_state.runtime_whitelist.add(comm.encode())
        return jsonify({"status": "added", "comm": comm})

    # ── Snapshot toggle ─────────────────────────────────────────────────────
    @app.route("/api/snapshot", methods=["GET"])
    def api_snapshot_status():
        enabled = alert_handler._snapshot_enabled if alert_handler else False
        return jsonify({"snapshot_enabled": enabled})

    @app.route("/api/snapshot/toggle", methods=["POST"])
    def api_snapshot_toggle():
        if not alert_handler:
            return jsonify({"status": "error", "message": "no alert handler"}), 500
        alert_handler._snapshot_enabled = not alert_handler._snapshot_enabled
        return jsonify({
            "status": "toggled",
            "snapshot_enabled": alert_handler._snapshot_enabled,
        })

    @app.route("/api/whitelist/remove", methods=["POST"])
    def api_whitelist_remove():
        data = request.get_json() or {}
        comm = data.get("comm", "").strip()
        runtime_whitelist.discard(comm)
        _save_whitelist(runtime_whitelist)
        if hasattr(dashboard_state, 'runtime_whitelist'):
            dashboard_state.runtime_whitelist.discard(comm.encode())
        return jsonify({"status": "removed", "comm": comm})

    # ── Protected processes ──────────────────────────────────────────────────
    PROTECTED_PIDS = {1}  # init/systemd
    PROTECTED_NAMES = {
        "gnome-shell", "gdbus", "Xorg", "Xwayland", "nautilus",
        "systemd", "sshd", "python3", "trace_dashboard",
        "dbus-daemon", "polkitd", "NetworkManager",
    }

    def _is_protected(pid):
        """Check if PID is a system/desktop process that should not be killed."""
        if pid in PROTECTED_PIDS:
            return True
        if pid == os.getpid():
            return True  # don't kill ourselves
        try:
            exe = os.readlink(f"/proc/{pid}/exe")
            if exe.startswith(("/usr/bin/", "/usr/sbin/", "/usr/lib/", "/snap/")):
                return True
        except (FileNotFoundError, PermissionError, OSError):
            pass
        try:
            with open(f"/proc/{pid}/comm", "r") as f:
                comm = f.read().strip()
            if comm in PROTECTED_NAMES:
                return True
        except (FileNotFoundError, PermissionError):
            pass
        return False

    @app.route("/api/kill/<int:pid>", methods=["POST"])
    def api_kill(pid):
        """Kill a process by PID. Protected processes are blocked."""
        if _is_protected(pid):
            return jsonify({"status": "protected", "pid": pid,
                            "message": "System/desktop process -- cannot kill from dashboard"}), 403

        # Return response FIRST, then kill in background
        # This prevents WebSocket disruption from blocking the HTTP response
        def _do_kill():
            time.sleep(0.5)  # let HTTP response reach browser first
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

        t = threading.Thread(target=_do_kill, daemon=True)
        t.start()

        # Try to get process info from existing alerts or PID state
        comm = "unknown"
        existing_alerts = dashboard_state.get_alerts()
        for a in existing_alerts:
            if a.get("pid") == pid and a.get("comm") and a["comm"] != "unknown":
                comm = a["comm"]
                break

        record = {
            "timestamp": time.time(),
            "pid": pid,
            "comm": comm,
            "cmdline": "",
            "prob": 0.0,
            "events_processed": 0,
            "chunks_processed": 0,
            "write_bytes": 0,
            "elapsed_sec": 0.0,
            "action": "kill (manual)",
            "source": "dashboard",
            "read_count": 0,
            "write_count": 0,
            "rename_count": 0,
            "ppid": 0,
            "files_affected": 0,
            "summary": {"encrypted": 0, "written_only": 0, "ransom_notes": 0, "targeted_not_encrypted": 0},
        }
        dashboard_state.record_alert(record)
        return jsonify({"status": "killed", "pid": pid})

    @app.route("/api/suspend/<int:pid>", methods=["POST"])
    def api_suspend(pid):
        """Suspend (SIGSTOP) a process by PID. Protected processes are blocked."""
        if _is_protected(pid):
            return jsonify({"status": "protected", "pid": pid,
                            "message": "System/desktop process -- cannot suspend from dashboard"}), 403

        def _do_suspend():
            time.sleep(0.5)
            try:
                os.kill(pid, signal.SIGSTOP)
            except (ProcessLookupError, PermissionError):
                pass

        t = threading.Thread(target=_do_suspend, daemon=True)
        t.start()
        return jsonify({"status": "suspended", "pid": pid})

    # ── WebSocket (using flask-sock) ─────────────────────────────────────────

    try:
        from flask_sock import Sock
        sock = Sock(app)

        @sock.route("/ws/events")
        def ws_events(ws):
            """Per-client WebSocket handler. Receives pushes from broadcaster."""
            q = queue.Queue(maxsize=50)
            with clients_lock:
                client_queues.add(q)
            try:
                while True:
                    try:
                        msg = q.get(timeout=30)
                        ws.send(msg)
                    except queue.Empty:
                        # Send keepalive ping
                        ws.send(json.dumps({"type": "ping"}))
            except Exception:
                pass
            finally:
                with clients_lock:
                    client_queues.discard(q)

    except ImportError:
        print("[WARN] flask-sock not installed -- WebSocket disabled, using polling fallback")

    # ── Broadcaster thread ───────────────────────────────────────────────────

    def broadcaster():
        """Push state snapshots to all connected WebSocket clients."""
        while True:
            time.sleep(dashboard_state.update_interval)
            try:
                snap = json.dumps(dashboard_state.snapshot(), default=str)
            except Exception:
                continue

            with clients_lock:
                dead = []
                for q in client_queues:
                    try:
                        q.put_nowait(snap)
                    except queue.Full:
                        dead.append(q)
                for q in dead:
                    client_queues.discard(q)

    broadcast_thread = threading.Thread(target=broadcaster, daemon=True,
                                        name="ws-broadcaster")
    broadcast_thread.start()

    return app
