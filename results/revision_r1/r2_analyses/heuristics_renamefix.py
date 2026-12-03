# heuristics_renamefix.py
# EXPERIMENTAL COPY of inference/heuristics.py for revision R2.2 (2026-10-27).
# Does NOT replace the deployed file. Adds exactly one new rule (Check 5b) and
# widens the "no evidence" bypass to recognise it, to fix the rename-only blind
# spot found in the deployed_sim.py replay: a process that encrypts by renaming
# files (Guunra; 4 Akira binaries; 1 Lockbit process) never populates
# paths_written, so Checks 2-5 never fire, and Check 6 ("no evidence") always
# penalises it by -0.3, regardless of how many files it renamed.
#
# Diff against inference/heuristics.py:
#   1. check() gains one new parameter: rename_count=0 (default keeps old
#      call sites working unchanged).
#   2. New Check 5b, same style/magnitude as the existing Check 5
#      (high_write_volume): rename_count > 50 -> +0.05, reason
#      "high_rename_volume:<n>".
#   3. Check 6's positive_indicators test also recognises "high_rename".
#
# Everything else (paths, extensions, trusted-process list, all other scoring)
# is byte-for-byte identical to the deployed file.

import os

SYSTEM_PATHS = (
    "/var/", "/usr/", "/lib/", "/lib64/", "/etc/", "/boot/", "/snap/",
    "/proc/", "/sys/", "/run/", "/tmp/", "/dev/",
)

USER_DATA_PATHS = (
    "/home/", "/media/", "/mnt/", "/opt/", "/srv/",
    "/root/",
)

RANSOM_EXTENSIONS = {
    ".encrypted", ".locked", ".crypt", ".enc", ".ransom",
    ".locky", ".cerber", ".zepto", ".odin", ".thor",
    ".aesir", ".zzzzz", ".crypted", ".crypto",
    ".tmp_",
    ".vemar",
    ".README_TO_RESTORE",
    ".monti",
}

TRUSTED_PROCESSES = {
    "dpkg", "dpkg-deb", "apt", "aptd", "apt-get", "apt-cache",
    "snap", "snapd", "packagekitd", "gpgv", "gpg",
    "rsyslogd", "journald", "systemd-journal", "journalctl",
    "depmod", "update-initramfs", "dkms",
    "unattended-upgr", "update-manager",
    "cron", "anacron", "logrotate",
    "firefox", "chrome", "thunderbird",
    "gnome-software", "software-center",
    "cp", "mv", "rsync", "tar", "gzip", "bzip2", "xz",
    "cat", "head", "tail", "less", "more", "grep", "find",
    "man", "info", "python3", "python", "pip", "node", "npm",
    "xdg-document-po", "xdg-desktop-por", "tracker-miner-f",
    "git", "git-remote-http", "soffice.bin",
    "7z", "as", "ld", "cc1", "xdelta3",
    "avahi-daemon", "dbus-daemon", "accounts-daemon",
    "fuse mainloop", "rs:main Q:Reg", "gmain",
    "apt.systemd.dai",
    "cmake",
}


class HeuristicChecker:
    """Post-model heuristic checks for a suspect process (rename-fix variant)."""

    def __init__(self):
        self.enabled = True

    def check(self, pid, comm, prob, paths_written, write_bytes, rename_count=0):
        if not self.enabled:
            return True, ["heuristics disabled"]

        reasons = []
        score = prob

        # ── Check 1: Trusted process ─────────────────────────────────────
        comm_lower = comm.lower().strip()
        if comm_lower in TRUSTED_PROCESSES:
            reasons.append(f"trusted_name:{comm_lower}")
            score -= 0.3

        cmdline = ""
        try:
            with open(f"/proc/{pid}/exe", "r") as _:
                pass
            exe_path = os.readlink(f"/proc/{pid}/exe")
            if exe_path.startswith(("/usr/bin/", "/usr/sbin/", "/usr/lib/",
                                     "/bin/", "/sbin/", "/lib/", "/snap/")):
                reasons.append(f"system_binary:{exe_path}")
                score -= 0.3
        except (FileNotFoundError, PermissionError, OSError):
            pass

        # ── Check 2: Path analysis ───────────────────────────────────────
        if paths_written:
            user_paths = sum(1 for p in paths_written if p.startswith(USER_DATA_PATHS))
            system_paths = sum(1 for p in paths_written if p.startswith(SYSTEM_PATHS))
            total = len(paths_written)
            user_ratio = user_paths / total if total > 0 else 0
            if user_ratio > 0.8:
                reasons.append(f"user_data_paths:{user_ratio:.0%}")
                score += 0.1
            elif system_paths > 0 and user_paths == 0:
                reasons.append(f"system_only_paths:{system_paths}")
                score -= 0.3

        # ── Check 3: Ransomware extension detection ──────────────────────
        if paths_written:
            ransom_ext_count = 0
            for p in paths_written:
                ext = os.path.splitext(p)[1].lower()
                base = os.path.basename(p)
                if ext in RANSOM_EXTENSIONS or any(base.endswith(r) for r in RANSOM_EXTENSIONS):
                    ransom_ext_count += 1
            if ransom_ext_count > 0:
                reasons.append(f"ransom_extensions:{ransom_ext_count}")
                score += 0.2

        # ── Check 4: Extension diversity ─────────────────────────────────
        if paths_written and len(paths_written) >= 10:
            extensions = set()
            for p in paths_written:
                ext = os.path.splitext(p)[1].lower()
                if ext:
                    extensions.add(ext)
            diversity = len(extensions) / len(paths_written) if paths_written else 0
            if diversity > 0.3:
                reasons.append(f"high_ext_diversity:{diversity:.2f}")
                score += 0.05

        # ── Check 5: Write volume for short-lived process ────────────────
        if write_bytes > 10 * 1024 * 1024 and len(paths_written) > 50:
            reasons.append(f"high_write_volume:{write_bytes/1024/1024:.1f}MB")
            score += 0.05

        # ── Check 5b (NEW): Rename volume ────────────────────────────────
        # Mirrors Check 5 in style/magnitude. Rename-only ransomware (Guunra;
        # a subset of Akira/Lockbit) never writes, so it never reaches Checks
        # 2-5; this gives it an evidence-bearing reason so Check 6 does not
        # penalise it purely for not having written anything.
        if rename_count > 50:
            reasons.append(f"high_rename_volume:{rename_count}")
            score += 0.05

        # ── Check 6: No evidence ─────────────────────────────────────────
        positive_indicators = sum(1 for r in reasons
                                  if "user_data" in r or "ransom_ext" in r
                                  or "high_write" in r or "high_rename" in r)
        if positive_indicators == 0 and len(reasons) == 0:
            reasons.append("no_evidence:no_paths_no_binary")
            score -= 0.3

        should_alert = score >= 0.85
        if not should_alert:
            reasons.append(f"suppressed:adjusted_score={score:.3f}")

        return should_alert, reasons
