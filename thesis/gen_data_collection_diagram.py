"""
Generate corrected data collection architecture diagram.
Reflects actual orchestrator_malware_final.py + sensor_full.py workflow.
Output: thesis/figures/data_collection_diagram.png
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os

os.makedirs(os.path.join(os.path.dirname(__file__), 'figures'), exist_ok=True)

fig, ax = plt.subplots(figsize=(20, 13))
ax.set_xlim(0, 20)
ax.set_ylim(0, 13)
ax.axis('off')
fig.patch.set_facecolor('white')

# ── helpers ───────────────────────────────────────────────────────────────────
def rbox(x, y, w, h, fc, ec, lw=1.8, ls='-', r=0.2, alpha=1.0, zorder=2):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle=f'round,pad=0,rounding_size={r}',
                       facecolor=fc, edgecolor=ec, linewidth=lw,
                       linestyle=ls, alpha=alpha, zorder=zorder)
    ax.add_patch(p)

def txt(x, y, s, size=9, weight='normal', color='black', ha='center', va='center', zorder=5, style='normal'):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color,
            ha=ha, va=va, zorder=zorder, multialignment='center', style=style)

def arr(x1, y1, x2, y2, color='#333333', lw=2.0, rad=0.0, style='->'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                                connectionstyle=f'arc3,rad={rad}'),
                zorder=6)

def arr_label(x, y, s, color, size=8):
    ax.text(x, y, s, fontsize=size, color=color, ha='center', va='center',
            zorder=7, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.9))


# ─────────────────────────────────────────────────────────────────────────────
# OUTER FRAME: Physical Host Machine
# ─────────────────────────────────────────────────────────────────────────────
rbox(0.25, 0.25, 19.5, 12.3, '#EBF5FB', '#2E86C1', lw=2.5, r=0.35)
txt(10, 12.25, 'PHYSICAL HOST MACHINE  (Research Workstation — Windows 11)', 14, 'bold', '#1A5276')

# ─────────────────────────────────────────────────────────────────────────────
# LEFT: Malware Orchestrator
# ─────────────────────────────────────────────────────────────────────────────
rbox(0.55, 5.2, 5.2, 6.6, '#D6EAF8', '#2874A6', lw=2.0)
txt(3.15, 11.45, 'Malware Orchestrator\n(orchestrator_malware_final.py)',
    11, 'bold', '#1A5276')

steps = [
    '1.  VBoxManage  →  Restore Snapshot',
    '2.  VBoxManage  →  Start VM (headless)',
    '3.  SSH  →  Start eBPF Sensor (root)',
    '4.  SSH  →  Start Benign Simulator  [Mixed mode]',
    '5.  SSH  →  Execute Malware  (pre-stored in VM)',
    '6.  SSH  →  Monitor until timeout / malware dies',
    '7.  SSH  →  Kill all processes',
    '8.  SFTP →  Fetch raw CSV from VM',
    '9.  Host →  Convert CSV to Parquet',
]
for i, s in enumerate(steps):
    ax.text(0.75, 10.7 - i * 0.57, s, fontsize=8, color='#1B2631',
            va='center', zorder=5, family='monospace')

# ─────────────────────────────────────────────────────────────────────────────
# BOTTOM LEFT: Host Local Storage
# ─────────────────────────────────────────────────────────────────────────────
rbox(0.55, 0.55, 5.2, 3.9, '#F2F3F4', '#717D7E', lw=1.8)
txt(3.15, 4.0, 'Host Local Storage', 11, 'bold', '#333333')
txt(3.15, 3.45, 'dataset_final_for_ai/', 9, 'normal', '#555555')
ax.text(0.85, 3.05, 'recording.parquet', fontsize=8.5, color='#555555', family='monospace', zorder=5)
ax.text(0.85, 2.65, 'process_tree.parquet', fontsize=8.5, color='#555555', family='monospace', zorder=5)
ax.text(0.85, 2.25, 'recording_metadata.json', fontsize=8.5, color='#555555', family='monospace', zorder=5)
ax.text(0.85, 1.75, '432 Parquet files total', fontsize=8, color='#888888', style='italic', zorder=5)
ax.text(0.85, 1.35, '10 ransomware families + Benign', fontsize=8, color='#888888', style='italic', zorder=5)

# ─────────────────────────────────────────────────────────────────────────────
# VM BOUNDARY (dashed)
# ─────────────────────────────────────────────────────────────────────────────
rbox(7.0, 0.55, 12.5, 11.2, '#FDFEFE', '#717D7E', lw=2.2, ls='--', r=0.3)
txt(13.25, 11.4, 'Isolated Guest VM  (Ubuntu 24.04 — VirtualBox)', 11, 'bold', '#424949')

# ─────────────────────────────────────────────────────────────────────────────
# VM — Malware Execution (top-left of VM)
# ─────────────────────────────────────────────────────────────────────────────
rbox(7.3, 8.0, 5.5, 3.0, '#FADBD8', '#C0392B', lw=1.8)
txt(10.05, 10.65, 'Malware Execution', 10.5, 'bold', '#7B241C')
txt(10.05, 10.1,
    'Pre-stored as encrypted .zip  →  7z extract  →  chmod 777  →  execute',
    8, color='#641E16')
txt(10.05, 9.6,
    'Families: Akira · BlackBasta · Guunra · HelloKitty · IceFire',
    7.5, color='#641E16')
txt(10.05, 9.25,
    'Lockbit · Monti · Nitrogen · RansomEXX · Sodinokibi',
    7.5, color='#641E16')
txt(10.05, 8.7, 'Label = 1  (Malware events)', 8, color='#922B21', weight='bold')
txt(10.05, 8.3, 'Process identified by name/hash match', 7.5, color='#641E16')

# ─────────────────────────────────────────────────────────────────────────────
# VM — Benign Simulator (top-right of VM)
# ─────────────────────────────────────────────────────────────────────────────
rbox(13.2, 8.0, 5.9, 3.0, '#FEF9E7', '#D4AC0D', lw=1.8)
txt(16.15, 10.65, 'Benign Simulator  [Mixed mode only]', 10.5, 'bold', '#7D6608')
txt(16.15, 10.05, 'Simulates real user workload', 8.5, color='#7D6608')
txt(16.15, 9.6,  'concurrently with malware execution', 8.5, color='#7D6608')
txt(16.15, 9.1,  'Tasks: file copy · compress (7z)', 8, color='#7D6608')
txt(16.15, 8.7,  'office open · web browsing', 8, color='#7D6608')
txt(16.15, 8.25, 'Label = 0  (Benign events)', 8, color='#7D6608', weight='bold')

# ─────────────────────────────────────────────────────────────────────────────
# VM — eBPF Sensor (green, large bottom)
# ─────────────────────────────────────────────────────────────────────────────
rbox(7.3, 0.85, 11.9, 6.8, '#EAFAF1', '#1E8449', lw=1.8)
txt(13.25, 7.3, 'eBPF Sensor  (sensor_full.py — runs as root, kernel space)',
    10.5, 'bold', '#145A32')
txt(13.25, 6.8,
    'Kernel hooks: vfs_read · vfs_write · security_inode_rename · vfs_open · vfs_unlink',
    8.5, color='#1E8449')
txt(13.25, 6.4,
    'Captures: PID, PPID, Timestamp (ns), OpCode, Path (7-level dentry walk), Offset, Size',
    8.5, color='#1E8449')
txt(13.25, 6.0,
    'perf ring buffer  →  Python userspace  →  writes CSV line-by-line',
    8, color='#1E8449', weight='bold')

# VM — Raw CSV Buffer
rbox(8.0, 1.25, 10.6, 4.0, '#FFFDE7', '#F9A825', lw=1.5)
txt(13.3, 4.95, 'Raw Event Log  (/var/log/sensor_logs/raw_data.bin)',
    9, 'bold', '#7D6608')
txt(13.3, 4.45,
    'Format: CSV  (Timestamp, PID, PPID, OpCode, Path, Offset, Size, Command)',
    8.5, color='#7D6608')
txt(13.3, 3.95, 'Written continuously during experiment run', 8, color='#999900', style='italic')
txt(13.3, 3.4,
    'Sensor protected:  chattr +i  (prevents malware from deleting sensor script)',
    7.5, color='#7D6608')
txt(13.3, 2.9,
    'Log dir protected: chattr +i /var/log/sensor_logs  (append-only directory)',
    7.5, color='#7D6608')
txt(13.3, 2.4,
    'If malware renames/encrypts the log file → orchestrator detects via ls wildcard',
    7.5, color='#7D6608')
txt(13.3, 1.85, 'Size: ~100 MB – 2 GB per run depending on family and duration',
    7.5, color='#888800', style='italic')

# ─────────────────────────────────────────────────────────────────────────────
# ARROWS
# ─────────────────────────────────────────────────────────────────────────────

# 1. VBoxManage: orchestrator → VM wall (top)
arr(5.75, 10.8, 7.0, 10.8, '#6C3483', lw=2.2)
arr_label(6.37, 11.05, 'VBoxManage\n(Snapshot Restore / Start VM)', '#6C3483', 7.5)

# 2. SSH: Start eBPF Sensor → sensor box
arr(5.75, 9.5, 7.3, 7.6, '#1E8449', lw=1.8, rad=-0.1)
arr_label(6.4, 8.8, 'SSH: Start\neBPF Sensor', '#1E8449', 7.5)

# 3. SSH: Execute Malware → malware box
arr(5.75, 8.6, 7.3, 9.6, '#C0392B', lw=2.0, rad=0.15)
arr_label(6.1, 9.45, 'SSH: Execute\nMalware', '#C0392B', 7.5)

# 4. SSH: Start Benign Simulator → benign box
arr(5.75, 7.7, 13.2, 9.2, '#D4AC0D', lw=1.8, rad=-0.15)
arr_label(9.5, 8.0, 'SSH: Start Benign Simulator  [Mixed mode]', '#D4AC0D', 7.5)

# 5. I/O events from malware → sensor (downward dashed)
arr(10.05, 8.0, 10.05, 7.7, '#1E8449', lw=1.5)
arr_label(11.0, 7.85, 'I/O events', '#1E8449', 7)

arr(16.15, 8.0, 16.15, 7.7, '#1E8449', lw=1.5)
arr_label(17.1, 7.85, 'I/O events', '#1E8449', 7)

# 6. SFTP: fetch CSV → orchestrator (bottom left)
arr(8.0, 2.3, 5.75, 2.3, '#E67E22', lw=2.5)
arr_label(6.87, 2.7, 'SFTP: Fetch raw CSV\n(paramiko sftp.get)', '#E67E22', 7.5)

# 7. Orchestrator → storage (CSV → Parquet conversion)
arr(3.15, 5.2, 3.15, 4.45, '#717D7E', lw=2.0)
arr_label(3.15, 4.85, 'generate_outputs()\nCSV → Parquet', '#717D7E', 7.5)

# ─────────────────────────────────────────────────────────────────────────────
# LEGEND
# ─────────────────────────────────────────────────────────────────────────────
legend_items = [
    mpatches.Patch(fc='#D6EAF8', ec='#2874A6', label='Host orchestrator (Python/Windows)'),
    mpatches.Patch(fc='#FADBD8', ec='#C0392B', label='Malware execution (pre-stored in VM)'),
    mpatches.Patch(fc='#FEF9E7', ec='#D4AC0D', label='Benign simulator (Mixed-mode only)'),
    mpatches.Patch(fc='#EAFAF1', ec='#1E8449', label='eBPF sensor (kernel, runs as root)'),
    mpatches.Patch(fc='#FFFDE7', ec='#F9A825', label='Raw CSV event log (VM-side)'),
    mpatches.Patch(fc='#F2F3F4', ec='#717D7E', label='Parquet dataset (Host-side output)'),
]
ax.legend(handles=legend_items, loc='lower right', fontsize=8.5,
          framealpha=0.95, edgecolor='#AAAAAA',
          bbox_to_anchor=(0.995, 0.005), title='Component Legend', title_fontsize=9)

plt.tight_layout(pad=0.3)
out = os.path.join(os.path.dirname(__file__), 'figures', 'data_collection_diagram.png')
plt.savefig(out, dpi=180, bbox_inches='tight', facecolor='white')
print(f'Saved: {out}')
plt.show()
