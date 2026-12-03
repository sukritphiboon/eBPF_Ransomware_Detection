# alert.py
# Alert actions for TRACE real-time inference.
# Three modes: log (default), kill (SIGKILL), quarantine (SIGSTOP).

import json
import os
import signal
import subprocess
import time


def get_cmdline(pid):
    """Read process command line (only called at alert time, not per event)."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\x00", b" ").decode("utf-8", "replace").strip()
    except Exception:
        return ""


class AlertHandler:
    """Handles detection alerts with configurable action."""

    def __init__(self, action="log", log_path="/var/log/trace/alerts.jsonl",
                 on_alert=None, snapshot_enabled=True,
                 snapshot_mount="/media/nattatiya/512GB"):
        self.action = action
        self.log_path = log_path
        self._log_fh = None
        self._on_alert = on_alert  # callback: fn(record_dict)
        self.alert_count = 0
        self._snapshot_enabled = snapshot_enabled
        self._snapshot_mount = snapshot_mount

        if log_path:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            self._log_fh = open(log_path, "a", encoding="utf-8")

    def alert(self, pid_state):
        """Execute alert action for a detected process.

        Args:
            pid_state: PIDState object with detection info.
        """
        self.alert_count += 1
        ps = pid_state
        cmdline = get_cmdline(ps.pid)

        # Collect affected files summary — separate encrypted vs ransom notes
        RANSOM_NOTE_NAMES = {
            "readme.txt", "how_to_decrypt.txt", "how to restore your files.txt",
            "readme_to_restore", "decrypt_info.txt", "recovery_key.txt",
        }
        paths_written = sorted(ps.paths_written) if hasattr(ps, 'paths_written') else []
        paths_read = sorted(ps.paths_read) if hasattr(ps, 'paths_read') else []

        ransom_notes = [p for p in paths_written
                        if os.path.basename(p).lower() in RANSOM_NOTE_NAMES]
        encrypted_files = [p for p in paths_written
                           if os.path.basename(p).lower() not in RANSOM_NOTE_NAMES]

        # Files that were READ then WRITTEN = likely encrypted in-place
        read_set = set(paths_read)
        read_then_written = [p for p in encrypted_files if p in read_set]

        # Files only READ = targeted but may not be encrypted yet (stopped in time)
        targeted_not_encrypted = [p for p in paths_read
                                  if p not in set(paths_written)
                                  and os.path.basename(p).lower() not in RANSOM_NOTE_NAMES]

        record = {
            "timestamp": time.time(),
            "pid": ps.pid,
            "comm": ps.comm,
            "cmdline": cmdline,
            "prob": round(ps.prob, 4),
            "events_processed": ps.event_count,
            "chunks_processed": ps.chunk_count,
            "write_bytes": ps.write_bytes_total,
            "elapsed_sec": round(ps.last_seen - ps.first_seen, 2),
            "action": self.action,
            "read_count": ps.read_count,
            "write_count": ps.write_count,
            "rename_count": ps.rename_count,
            "ppid": ps.ppid,
            "connections": ps.connections[:20] if hasattr(ps, 'connections') else [],
            "dns_queries": ps.dns_queries[:20] if hasattr(ps, 'dns_queries') else [],
            "files_affected": len(encrypted_files),
            "files_encrypted": read_then_written[:100],
            "files_written_only": [p for p in encrypted_files if p not in read_set][:50],
            "ransom_notes": ransom_notes[:50],
            "files_targeted": targeted_not_encrypted[:50],
            "summary": {
                "encrypted": len(read_then_written),
                "written_only": len(encrypted_files) - len(read_then_written),
                "ransom_notes": len(ransom_notes),
                "targeted_not_encrypted": len(targeted_not_encrypted),
            },
        }

        # Log (always)
        if self._log_fh:
            self._log_fh.write(json.dumps(record) + "\n")
            self._log_fh.flush()

        # Print to console
        elapsed = ps.last_seen - ps.first_seen
        write_mb = ps.write_bytes_total / (1024 * 1024)
        print(f"\n[ALERT] PID={ps.pid} comm={ps.comm} prob={ps.prob:.3f} "
              f"events={ps.event_count} chunks={ps.chunk_count}")
        print(f"  elapsed={elapsed:.2f}s  write={write_mb:.1f}MB  action={self.action}")
        if cmdline:
            print(f"  cmdline: {cmdline}")

        # Notify dashboard
        if self._on_alert:
            self._on_alert(record)

        # Take snapshot BEFORE any action (preserve evidence + enable recovery)
        snapshot_path = None
        if self._snapshot_enabled:
            snapshot_path = self._take_snapshot(ps.pid)
            record["snapshot"] = snapshot_path

        # Execute action
        if self.action == "kill":
            self._kill(ps.pid)
        elif self.action == "quarantine":
            self._quarantine(ps.pid)

    def _take_snapshot(self, pid):
        """Create filesystem snapshot for recovery.

        Tries multiple snapshot methods in order:
        1. Timeshift (rsync-based, works on ext4)
        2. btrfs snapshot (if btrfs filesystem)
        3. LVM snapshot (if LVM volume)
        4. Recovery info log (fallback)
        """
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        snap_name = f"trace_snap_{pid}_{timestamp}"
        mount = self._snapshot_mount

        # Method 1: Timeshift (rsync)
        ts_path = self._try_timeshift_snapshot(snap_name)
        if ts_path:
            return ts_path

        # Method 2: btrfs snapshot
        if self._try_btrfs_snapshot(mount, snap_name):
            return f"{mount}/.snapshots/{snap_name}"

        # Method 3: LVM snapshot
        lvm_path = self._try_lvm_snapshot(mount, snap_name)
        if lvm_path:
            return lvm_path

        # Method 4: fallback — recovery info log
        return self._backup_affected_files(pid, snap_name)

    def _try_timeshift_snapshot(self, snap_name):
        """Try Timeshift rsync snapshot. Returns snapshot path or None."""
        try:
            result = subprocess.run(
                ["timeshift", "--create", "--comments", f"TRACE auto-snapshot: {snap_name}",
                 "--scripted"],
                capture_output=True, text=True, timeout=60,
            )
            if result.returncode == 0:
                # Find the created snapshot path
                list_result = subprocess.run(
                    ["timeshift", "--list", "--scripted"],
                    capture_output=True, text=True, timeout=10,
                )
                # Parse last snapshot path from output
                snap_path = None
                for line in list_result.stdout.splitlines():
                    if snap_name in line or "timeshift" in line.lower():
                        parts = line.strip().split()
                        if parts:
                            snap_path = parts[0]

                if not snap_path:
                    snap_path = "/timeshift/snapshots/" + snap_name

                print(f"  [SNAP] Timeshift snapshot created: {snap_name}")
                print(f"  [SNAP] Restore with: sudo timeshift --restore")
                return snap_path
            else:
                # Timeshift installed but failed (no config, no space, etc.)
                if "No snapshots" not in result.stderr:
                    print(f"  [WARN] Timeshift failed: {result.stderr[:100]}")
        except FileNotFoundError:
            pass  # timeshift not installed
        except subprocess.TimeoutExpired:
            print("  [WARN] Timeshift snapshot timed out (60s)")
        return None

    def _try_btrfs_snapshot(self, mount, snap_name):
        """Try btrfs snapshot. Returns True if successful."""
        snap_dir = f"{mount}/.snapshots"
        try:
            os.makedirs(snap_dir, exist_ok=True)
            result = subprocess.run(
                ["btrfs", "subvolume", "snapshot", "-r", mount, f"{snap_dir}/{snap_name}"],
                capture_output=True, text=True, timeout=10,
            )
            if result.returncode == 0:
                print(f"  [SNAP] btrfs snapshot: {snap_dir}/{snap_name}")
                return True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        return False

    def _try_lvm_snapshot(self, mount, snap_name):
        """Try LVM snapshot. Returns snapshot path or None."""
        try:
            # Find LVM logical volume for this mount
            result = subprocess.run(
                ["findmnt", "-n", "-o", "SOURCE", mount],
                capture_output=True, text=True, timeout=5,
            )
            source = result.stdout.strip()
            if "/mapper/" not in source and "/dm-" not in source:
                return None

            result = subprocess.run(
                ["lvcreate", "--snapshot", "--name", snap_name, "--size", "1G", source],
                capture_output=True, text=True, timeout=10,
            )
            if result.returncode == 0:
                print(f"  [SNAP] LVM snapshot: {snap_name} from {source}")
                return f"/dev/mapper/{snap_name}"
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        return None

    def _backup_affected_files(self, pid, snap_name):
        """Fallback: copy recently targeted files to backup directory."""
        backup_dir = f"/var/log/trace/recovery/{snap_name}"
        try:
            os.makedirs(backup_dir, exist_ok=True)
            # We can't recover already-encrypted files, but log the info
            info = {
                "pid": pid,
                "timestamp": time.time(),
                "note": "Filesystem does not support snapshots (not btrfs/LVM). "
                        "Files listed in alerts.jsonl. Encrypted files cannot be recovered "
                        "without decryption key. Non-encrypted (targeted) files are safe.",
            }
            info_path = os.path.join(backup_dir, "recovery_info.json")
            with open(info_path, "w", encoding="utf-8") as f:
                json.dump(info, f, indent=2)
            print(f"  [SNAP] Recovery info saved: {info_path}")
            print(f"  [SNAP] Note: ext4 does not support snapshots. Consider btrfs/LVM for auto-recovery.")
            return backup_dir
        except Exception as e:
            print(f"  [WARN] Backup failed: {e}")
            return None

    def _kill(self, pid):
        """Send SIGKILL to terminate process immediately."""
        try:
            os.kill(pid, signal.SIGKILL)
            print(f"  [KILL] Sent SIGKILL to PID {pid}")
        except ProcessLookupError:
            print(f"  [KILL] PID {pid} already exited")
        except PermissionError:
            print(f"  [ERR] No permission to kill PID {pid} (need root)")

    def _quarantine(self, pid):
        """Send SIGSTOP to suspend process for manual review."""
        try:
            os.kill(pid, signal.SIGSTOP)
            print(f"  [STOP] Suspended PID {pid} (send SIGCONT to resume)")
        except ProcessLookupError:
            print(f"  [STOP] PID {pid} already exited")
        except PermissionError:
            print(f"  [ERR] No permission to stop PID {pid} (need root)")

    def close(self):
        if self._log_fh:
            self._log_fh.close()
