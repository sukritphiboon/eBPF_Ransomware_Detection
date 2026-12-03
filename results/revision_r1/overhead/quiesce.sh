#!/bin/bash
# quiesce.sh on|off|status
#
# Pause Ubuntu's background maintenance (snap auto-refresh, apt daily jobs, fwupd, man-db,
# motd news) while the overhead measurement runs, then put everything back.
#
# Why: on the benign test VM the first smoke run was measured while snapd downloaded updates,
# apt rebuilt its cache and the journal grew, on a root filesystem that was 93% full.  Those
# jobs slowed some workloads by 8-20x and finally filled "/" completely.
#
# What it changes (all reversible, recorded in $STATE):
#   - stops the listed systemd timers (they return by themselves after a reboot)
#   - stops packagekit.service if it is running (it restarts on demand)
#   - "snap refresh --hold" (persists across reboots until "off" runs "snap refresh --unhold")
# It does NOT install, remove or update any package and does not touch /etc.
#
# Usage:  sudo bash quiesce.sh on        # before run_overhead.py
#         sudo bash quiesce.sh status
#         sudo bash quiesce.sh off       # after the campaign (or after a failure)

set -u
STATE="${QUIESCE_STATE:-/var/tmp/overhead_quiesce_state.txt}"
TIMERS="apt-daily.timer apt-daily-upgrade.timer fwupd-refresh.timer man-db.timer motd-news.timer update-notifier-download.timer update-notifier-motd.timer"

if [ "$(id -u)" != "0" ]; then
    echo "run with sudo" >&2
    exit 1
fi

show_status() {
    echo "-- timers"
    for t in $TIMERS; do
        printf '   %-36s %s\n' "$t" "$(systemctl is-active "$t" 2>/dev/null || true)"
    done
    echo "-- packagekit: $(systemctl is-active packagekit.service 2>/dev/null || true)"
    if command -v snap >/dev/null 2>&1; then
        echo "-- snap refresh schedule:"
        snap refresh --time 2>&1 | sed 's/^/   /' | head -6
    fi
    echo "-- loadavg: $(cat /proc/loadavg)"
    echo "-- root free: $(df -h / | tail -1 | awk '{print $4 " free, " $5 " used"}')"
    [ -f "$STATE" ] && { echo "-- state file $STATE:"; sed 's/^/   /' "$STATE"; }
    return 0
}

case "${1:-status}" in
    on)
        if [ -f "$STATE" ]; then
            echo "state file $STATE already exists: already quiesced? run 'status' or 'off' first" >&2
            exit 1
        fi
        : > "$STATE"
        for t in $TIMERS; do
            if systemctl is-active --quiet "$t" 2>/dev/null; then
                echo "timer $t" >> "$STATE"
                systemctl stop "$t"
            fi
        done
        if systemctl is-active --quiet packagekit.service 2>/dev/null; then
            echo "packagekit stopped" >> "$STATE"
            systemctl stop packagekit.service
        fi
        if command -v snap >/dev/null 2>&1; then
            if snap refresh --hold >/dev/null 2>&1; then
                echo "snaphold" >> "$STATE"
            else
                echo "WARNING: 'snap refresh --hold' failed; snap may still refresh" >&2
            fi
        fi
        echo "quiesced. Recorded in $STATE"
        show_status
        ;;
    off)
        if [ ! -f "$STATE" ]; then
            echo "no state file ($STATE): nothing to restore" >&2
            exit 0
        fi
        while read -r kind name; do
            case "$kind" in
                timer)    systemctl start "$name" ;;
                snaphold) snap refresh --unhold >/dev/null 2>&1 || echo "WARNING: 'snap refresh --unhold' failed" >&2 ;;
            esac
        done < "$STATE"
        rm -f "$STATE"
        echo "restored."
        show_status
        ;;
    status)
        show_status
        ;;
    *)
        echo "usage: sudo bash quiesce.sh on|off|status" >&2
        exit 2
        ;;
esac
