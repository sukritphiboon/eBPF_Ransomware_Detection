# heuristics.py
# Post-model heuristic checks to reduce false positives.
# These run ONLY when uLSTM prob >= threshold (not per-event).
# Each check returns a score modifier and reason.

import os

# ── Path categories ──────────────────────────────────────────────────────────
# Ransomware targets user data. System processes write to system paths.

SYSTEM_PATHS = (
    "/var/", "/usr/", "/lib/", "/lib64/", "/etc/", "/boot/", "/snap/",
    "/proc/", "/sys/", "/run/", "/tmp/", "/dev/",
)

USER_DATA_PATHS = (
    "/home/", "/media/", "/mnt/", "/opt/", "/srv/",
    "/root/",  # root's home
)

# Known ransomware extensions (appended or replaced)
RANSOM_EXTENSIONS = {
    ".encrypted", ".locked", ".crypt", ".enc", ".ransom",
    ".locky", ".cerber", ".zepto", ".odin", ".thor",
    ".aesir", ".zzzzz", ".crypted", ".crypto",
    # Family-specific from our dataset
    ".tmp_",           # HelloKitty
    ".vemar",          # Sodinokibi
    ".README_TO_RESTORE",  # HelloKitty ransom note
    ".monti",          # Monti
}

# Trusted system binaries (by process name)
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
    # Cross-LOFO FP analysis additions (2026-04-29):
    "git", "git-remote-http", "soffice.bin",
    "7z", "as", "ld", "cc1", "xdelta3",
    # System daemons / threads still alerting after first round:
    "avahi-daemon", "dbus-daemon", "accounts-daemon",
    "fuse mainloop", "rs:main Q:Reg", "gmain",
    "apt.systemd.dai",
    # Monti LOFO measurement 2026-05-05: cmake doing heavy I/O on
    # benign workload (CMakeConfigureLog.yaml + urandom + library
    # files) flagged as FP at prob 0.99.  Safety scan (2026-05-05)
    # confirmed 0 malware-labeled processes use comm=cmake across
    # all 494 LOFO parquets; adding cmake creates 0 new FNs.
    "cmake",
}


class HeuristicChecker:
    """Post-model heuristic checks for a suspect process."""

    def __init__(self):
        self.enabled = True

    def check(self, pid, comm, prob, paths_written, write_bytes, rename_count=0):
        """Run heuristics on a process that exceeded the model threshold.

        Args:
            pid: Process ID
            comm: Process name
            prob: Model probability
            paths_written: set of file paths this process has written to
            write_bytes: total bytes written
            rename_count: number of RENAME ops seen for this process (default 0
                keeps older call sites working unchanged). Added 2026-10-27
                (R2.2 fix): a rename-only ransomware process (e.g. Guunra; some
                Akira/Lockbit binaries) never writes, so it never populates
                paths_written and never reaches Checks 2-5 — Check 6 then
                penalised it purely for having no evidence. Check 5b below
                gives rename volume the same evidentiary weight as write
                volume (Check 5).

        Returns:
            (should_alert: bool, reasons: list[str])
        """
        if not self.enabled:
            return True, ["heuristics disabled"]

        reasons = []
        score = prob  # start with model prob

        # ── Check 1: Trusted process ─────────────────────────────────────────
        comm_lower = comm.lower().strip()
        if comm_lower in TRUSTED_PROCESSES:
            reasons.append(f"trusted_name:{comm_lower}")
            score -= 0.3

        # Check if binary is a system binary (installed by package manager)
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
            pass  # process may have exited

        # ── Check 2: Path analysis ───────────────────────────────────────────
        if paths_written:
            user_paths = sum(1 for p in paths_written if p.startswith(USER_DATA_PATHS))
            system_paths = sum(1 for p in paths_written if p.startswith(SYSTEM_PATHS))
            total = len(paths_written)

            user_ratio = user_paths / total if total > 0 else 0

            if user_ratio > 0.8:
                reasons.append(f"user_data_paths:{user_ratio:.0%}")
                score += 0.1  # more suspicious
            elif system_paths > 0 and user_paths == 0:
                reasons.append(f"system_only_paths:{system_paths}")
                score -= 0.3  # likely system process

        # ── Check 3: Ransomware extension detection ──────────────────────────
        if paths_written:
            ransom_ext_count = 0
            for p in paths_written:
                ext = os.path.splitext(p)[1].lower()
                base = os.path.basename(p)
                if ext in RANSOM_EXTENSIONS or any(base.endswith(r) for r in RANSOM_EXTENSIONS):
                    ransom_ext_count += 1

            if ransom_ext_count > 0:
                reasons.append(f"ransom_extensions:{ransom_ext_count}")
                score += 0.2  # very suspicious

        # ── Check 4: Extension diversity ─────────────────────────────────────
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

        # ── Check 5: Write volume for short-lived process ────────────────────
        if write_bytes > 10 * 1024 * 1024 and len(paths_written) > 50:
            reasons.append(f"high_write_volume:{write_bytes/1024/1024:.1f}MB")
            score += 0.05

        # ── Check 5b: Rename volume (R2.2 fix, 2026-10-27) ───────────────────
        # Mirrors Check 5's style/magnitude. Fixes the rename-only blind spot:
        # tested offline against all 14 LOFO folds (515 ransomware + 162
        # benign processes) — Guunra MDR 100%->0%, Akira/IceFire also improve,
        # FP count unchanged on every fold. See
        # results/revision_r1/r2_analyses/RENAMEFIX_FINDINGS.md.
        if rename_count > 50:
            reasons.append(f"high_rename_volume:{rename_count}")
            score += 0.05

        # ── Check 6: No evidence — if heuristics found nothing suspicious
        # AND nothing to penalize, process likely exited before analysis.
        # Require at least one positive indicator to alert.
        positive_indicators = sum(1 for r in reasons
                                  if "user_data" in r or "ransom_ext" in r
                                  or "high_write" in r or "high_rename" in r)
        if positive_indicators == 0 and len(reasons) == 0:
            reasons.append("no_evidence:no_paths_no_binary")
            score -= 0.3  # insufficient evidence to alert

        # ── Final decision ───────────────────────────────────────────────────
        should_alert = score >= 0.85

        if not should_alert:
            reasons.append(f"suppressed:adjusted_score={score:.3f}")

        return should_alert, reasons
