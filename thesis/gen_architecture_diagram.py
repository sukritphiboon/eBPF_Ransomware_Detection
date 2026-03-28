"""
Generate TRACE System Architecture Overview diagram for Chapter 3.
v6: Fixed spacing, text overflow, label positioning.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(1, 1, figsize=(16, 14))
ax.set_xlim(0, 16)
ax.set_ylim(0, 14)
ax.axis('off')
fig.patch.set_facecolor('#ffffff')
ax.set_facecolor('#ffffff')

C_KERNEL_BG = '#eff6ff'
C_USER_BG   = '#f0fdf4'
C_KERNEL    = '#dbeafe'
C_USER      = '#dcfce7'
C_MODEL     = '#ede9fe'
C_DETECT    = '#fef3c7'
C_RESP      = '#fee2e2'
C_DASH      = '#e0f2fe'
C_PERF      = '#f0f9ff'
C_TEXT      = '#1f2937'
C_SUB       = '#4b5563'
C_ARROW     = '#6b7280'

def box(x, y, w, h, color, border, title, items, title_color='#1e40af'):
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                           facecolor=color, edgecolor=border, linewidth=1.8)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h - 0.32, title, ha='center', va='top',
            fontsize=9.5, fontweight='bold', color=title_color, fontfamily='monospace')
    for i, item in enumerate(items):
        ax.text(x + w/2, y + h - 0.75 - i*0.33, item, ha='center', va='top',
                fontsize=7.5, color=C_SUB, fontfamily='monospace')

def arrow(x1, y1, x2, y2, label='', color=C_ARROW):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=2))
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx, my + 0.18, label, fontsize=7, color=color,
                fontfamily='monospace', ha='center',
                bbox=dict(boxstyle='round,pad=0.12', facecolor='white', edgecolor='none'))

# ── Title ──
ax.text(8, 13.7, 'TRACE: System Architecture Overview', ha='center', va='top',
        fontsize=18, fontweight='bold', color=C_TEXT, fontfamily='monospace')

# ================================================================
# KERNEL SPACE (y = 10.0 to 13.0)
# ================================================================
kernel_bg = FancyBboxPatch((0.4, 10.0), 15.2, 3.0, boxstyle="round,pad=0.2",
                            facecolor=C_KERNEL_BG, edgecolor='#3b82f6',
                            linewidth=2.5, linestyle='--')
ax.add_patch(kernel_bg)
# Label OUTSIDE the inner boxes (top-left corner of zone)
ax.text(0.8, 12.75, 'KERNEL SPACE', fontsize=11, fontweight='bold', color='#1d4ed8',
        fontfamily='monospace')

# Inner boxes start lower to not overlap with label
box(0.8, 10.3, 7.5, 2.1, C_KERNEL, '#3b82f6', 'eBPF VFS Probes (sensor_full.py)', [
    'Hooks: vfs_read | vfs_write | vfs_rename',
    'Captures per event: timestamp, PID, PPID,',
    '  opcode, size, offset, path (d0-d6), comm',
    'tracepoint: sched_process_exit (PID cleanup)',
], '#1e40af')

box(8.8, 10.5, 6.4, 1.7, C_PERF, '#93c5fd', 'Shared Ring Buffer', [
    'BPF_RINGBUF_OUTPUT',
    '16 MB shared (all CPUs)',
    'Per-CPU array (512B stack safe)',
], '#2563eb')

arrow(8.3, 11.35, 8.8, 11.35, 'events')

# ================================================================
# GAP between Kernel and Userspace (y = 8.5 to 10.0)
# ================================================================
# Arrow: Perf Buffer → down through gap → into Event Filtering
ax.plot([12.0, 12.0], [10.5, 9.2], color='#3b82f6', lw=2)
ax.plot([12.0, 2.5], [9.2, 9.2], color='#3b82f6', lw=2)
ax.annotate('', xy=(2.5, 8.5), xytext=(2.5, 9.2),
            arrowprops=dict(arrowstyle='->', color='#3b82f6', lw=2))
ax.text(7.2, 9.4, 'ring_buffer_poll()', fontsize=8, color='#3b82f6',
        fontfamily='monospace', ha='center', fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='#3b82f6', linewidth=0.8))

# ================================================================
# USERSPACE (y = 0.5 to 8.5)
# ================================================================
user_bg = FancyBboxPatch((0.4, 0.5), 15.2, 8.0, boxstyle="round,pad=0.2",
                          facecolor=C_USER_BG, edgecolor='#16a34a',
                          linewidth=2.5, linestyle='--')
ax.add_patch(user_bg)
ax.text(0.8, 8.2, 'USERSPACE (Python)', fontsize=11, fontweight='bold', color='#15803d',
        fontfamily='monospace')

# ── Row 1: Processing (y=5.8, h=2.0) ──
box(0.8, 5.8, 3.3, 2.0, C_USER, '#16a34a', 'Event Filtering', [
    'Path: 7-level dentry (d0-d6)',
    'Disk prefix filter',
    'Blacklist + whitelist',
    'Process name decode',
], '#15803d')

box(4.4, 5.8, 3.3, 2.0, C_USER, '#16a34a', '10-bit Tokenizer', [
    'Token1: [0|dt(4)|sz(4)|op(1)]',
    'Token2: [1|off(6)|aux(3)]',
    'VOCAB_SIZE = 1,024',
    '2 tokens per I/O event',
], '#15803d')

box(8.0, 5.8, 3.8, 2.0, C_MODEL, '#7c3aed', 'Stateful micro-LSTM', [
    'Embed(1024,128)->LSTM(128,64)',
    'FC(64,32)->FC(32,1)',
    '182,849 params',
    'CHUNK = 100 events',
], '#6d28d9')

arrow(4.1, 6.8, 4.4, 6.8, 'events')
arrow(7.7, 6.8, 8.0, 6.8, 'tokens')

# ── Arrow model -> detection (L-shape in gap y=5.3-5.8) ──
ax.plot([9.9, 9.9], [5.8, 5.45], color='#7c3aed', lw=1.5)
ax.plot([9.9, 2.5], [5.45, 5.45], color='#7c3aed', lw=1.5)
ax.annotate('', xy=(2.5, 5.3), xytext=(2.5, 5.45),
            arrowprops=dict(arrowstyle='->', color='#7c3aed', lw=1.5))
ax.text(6.2, 5.58, 'prob >= threshold', fontsize=7, color='#7c3aed',
        fontfamily='monospace', ha='center',
        bbox=dict(boxstyle='round,pad=0.1', facecolor='white', edgecolor='#7c3aed', linewidth=0.5))

# ── Row 2: Detection + Response (y=2.5, h=2.6) ──
box(0.8, 2.5, 3.5, 2.6, C_DETECT, '#d97706', '3-Layer Detection', [
    'L1: uLSTM prob >= 0.85',
    'L2: sustained 3 chunks',
    '    (300 events)',
    'L3: heuristic check',
    '    trusted process: -0.3',
    '    system binary: -0.3',
    '    user data path: +0.1',
], '#92400e')

box(4.6, 2.5, 3.5, 2.6, C_RESP, '#dc2626', 'Quarantine & Response', [
    'SIGSTOP (auto quarantine)',
    'File forensics:',
    '  Encrypted | Written-only',
    '  Ransom notes',
    '  Targeted (saved by SIGSTOP)',
    'Snapshot recovery',
    'Export CSV',
], '#991b1b')

box(8.4, 2.5, 6.8, 2.6, C_DASH, '#0284c7', 'Web Dashboard (Flask + React/TypeScript)', [
    'Real-time WebSocket (1 Hz updates)',
    'Timeline: Event Rate + Max Probability',
    'Process Table: ALERT / SUSPICIOUS / NORMAL',
    'Alert History + expandable file details',
    'Resource Monitor: CPU%, Memory RSS',
    'Whitelist / Ignore management',
], '#0c4a6e')

arrow(4.3, 3.8, 4.6, 3.8, 'ALERT', '#dc2626')
arrow(8.1, 3.8, 8.4, 3.8, 'state')

# ── Legend (y=0.8) ──
legend_data = [
    (C_KERNEL, '#3b82f6', 'Kernel (eBPF)'),
    (C_USER, '#16a34a', 'Userspace'),
    (C_MODEL, '#7c3aed', 'ML Model'),
    (C_DETECT, '#d97706', 'Detection'),
    (C_RESP, '#dc2626', 'Response'),
    (C_DASH, '#0284c7', 'Dashboard'),
]
for i, (fill, border, label) in enumerate(legend_data):
    x = 0.8 + i * 2.5
    ax.add_patch(FancyBboxPatch((x, 0.75), 0.35, 0.35, boxstyle="round,pad=0.05",
                                 facecolor=fill, edgecolor=border, linewidth=1.2))
    ax.text(x + 0.5, 0.92, label, fontsize=7, color=C_TEXT, va='center', fontfamily='monospace')

plt.tight_layout(pad=0.5)
out = 'D:/MyProject/thesis/figures/fig3_2_system_architecture.png'
plt.savefig(out, dpi=200, bbox_inches='tight', facecolor='#ffffff')
print(f'[OK] Saved: {out}')
plt.close()
