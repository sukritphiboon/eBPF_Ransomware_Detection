"""
Generate Per-PID State lifecycle diagram.
Shows how token buffer, hidden state, and I/O counters flow across chunks.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(1, 1, figsize=(14, 8))
ax.set_xlim(0, 14)
ax.set_ylim(0, 8)
ax.axis('off')
fig.patch.set_facecolor('#ffffff')

C_BUF = '#dbeafe'
C_LSTM = '#ede9fe'
C_STATE = '#fef3c7'
C_ALERT = '#fee2e2'
C_TEXT = '#1f2937'
C_SUB = '#4b5563'

def box(x, y, w, h, color, border, title, items, tc='#1e40af'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                                 facecolor=color, edgecolor=border, linewidth=1.5))
    ax.text(x + w/2, y + h - 0.22, title, ha='center', va='top',
            fontsize=9, fontweight='bold', color=tc, fontfamily='monospace')
    for i, item in enumerate(items):
        ax.text(x + w/2, y + h - 0.55 - i*0.28, item, ha='center', va='top',
                fontsize=7.5, color=C_SUB, fontfamily='monospace')

def arrow(x1, y1, x2, y2, label='', color='#6b7280'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=1.8))
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx, my + 0.15, label, fontsize=7, color=color, ha='center',
                fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.1', facecolor='white', edgecolor='none'))

# Title
ax.text(7, 7.7, 'Per-PID State Lifecycle', ha='center', fontsize=16,
        fontweight='bold', color=C_TEXT, fontfamily='monospace')
ax.text(7, 7.35, 'Each process has independent state — never shared between PIDs',
        ha='center', fontsize=8, color=C_SUB, fontfamily='monospace')

# ── PID State box (central) ──
ax.add_patch(FancyBboxPatch((4.5, 3.8), 5, 3.2, boxstyle="round,pad=0.12",
                             facecolor='#f8fafc', edgecolor='#94a3b8', linewidth=2, linestyle='--'))
ax.text(7, 6.75, 'PIDState (per process)', ha='center', fontsize=10,
        fontweight='bold', color='#475569', fontfamily='monospace')

box(4.7, 5.5, 2.2, 1.0, C_BUF, '#3b82f6', 'Token Buffer', [
    'list of token IDs',
    'flush at 100 events',
], '#1e40af')

box(7.1, 5.5, 2.2, 1.0, C_LSTM, '#7c3aed', 'Hidden State', [
    'h: (1, 64) tensor',
    'c: (1, 64) tensor',
], '#6d28d9')

box(4.7, 4.0, 2.2, 1.2, C_STATE, '#d97706', 'I/O Counters', [
    'read_count',
    'write_count',
    'rename_count',
], '#92400e')

box(7.1, 4.0, 2.2, 1.2, C_ALERT, '#dc2626', 'Detection State', [
    'prob (0.0 - 1.0)',
    'consecutive_high',
    'alerted (bool)',
], '#991b1b')

# ── Left: Events coming in ──
box(0.3, 5.5, 2.5, 1.0, '#dcfce7', '#16a34a', 'eBPF Event', [
    'ts, opcode, size, offset',
], '#15803d')

arrow(2.8, 6.0, 4.7, 6.0, 'tokenize')

# ── Right: Model inference ──
box(10.5, 5.5, 3.2, 1.0, C_LSTM, '#7c3aed', 'uLSTM Forward Pass', [
    'input: buffer + hidden',
    'output: prob + new hidden',
], '#6d28d9')

arrow(9.5, 6.0, 10.5, 6.0, 'chunk ready')
arrow(10.5, 5.5, 9.3, 5.0, 'update hidden', '#7c3aed')
arrow(10.5, 5.2, 9.3, 4.5, 'update prob', '#dc2626')

# ── Bottom: Lifecycle ──
ax.text(7, 3.3, 'Lifecycle', ha='center', fontsize=10, fontweight='bold',
        color=C_TEXT, fontfamily='monospace')

# Create
box(0.3, 1.5, 3.0, 1.4, '#dcfce7', '#16a34a', 'CREATE', [
    'First event for PID',
    'buffer=[], hidden=None',
    'counters=0, prob=0.0',
], '#15803d')

# Active
box(4.0, 1.5, 3.0, 1.4, C_BUF, '#3b82f6', 'ACTIVE', [
    'Events accumulate in buffer',
    'Chunks sent to uLSTM',
    'Hidden state carries forward',
], '#1e40af')

# Alert or Suppress
box(7.7, 1.5, 3.0, 1.4, C_ALERT, '#dc2626', 'ALERT / SUPPRESS', [
    'prob >= 0.85 sustained 3x',
    'Heuristic pass -> ALERT',
    'Heuristic fail -> SUPPRESS',
], '#991b1b')

# Cleanup
box(11.3, 1.5, 2.4, 1.4, '#f3f4f6', '#9ca3af', 'CLEANUP', [
    'sched_process_exit',
    'or periodic /proc check',
    'State deleted from dict',
], '#374151')

arrow(3.3, 2.2, 4.0, 2.2)
arrow(7.0, 2.2, 7.7, 2.2)
arrow(10.7, 2.2, 11.3, 2.2)

# PID reuse warning
ax.text(12.5, 0.8, 'PID reuse: new process\ngets fresh state (not old hidden)',
        ha='center', fontsize=7, color='#dc2626', fontfamily='monospace', style='italic')

plt.tight_layout()
out = 'D:/MyProject/thesis/figures/fig_pid_state_lifecycle.png'
plt.savefig(out, dpi=200, bbox_inches='tight', facecolor='#ffffff')
print(f'[OK] Saved: {out}')
