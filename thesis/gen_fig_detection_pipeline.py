"""
Generate 3-Layer Detection Pipeline flow diagram.
Shows how prob flows through threshold → sustained → heuristic → alert/suppress.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(1, 1, figsize=(14, 7))
ax.set_xlim(0, 14)
ax.set_ylim(0, 7)
ax.axis('off')
fig.patch.set_facecolor('#ffffff')

C_TEXT = '#1f2937'
C_SUB = '#4b5563'

def box(x, y, w, h, color, border, title, items, tc='#1e40af'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                                 facecolor=color, edgecolor=border, linewidth=1.5))
    ax.text(x + w/2, y + h - 0.25, title, ha='center', va='top',
            fontsize=9.5, fontweight='bold', color=tc, fontfamily='monospace')
    for i, item in enumerate(items):
        ax.text(x + w/2, y + h - 0.6 - i*0.28, item, ha='center', va='top',
                fontsize=7.5, color=C_SUB, fontfamily='monospace')

def diamond(x, y, w, h, color, border, text, tc='white'):
    pts = [(x, y+h/2), (x+w/2, y+h), (x+w, y+h/2), (x+w/2, y)]
    from matplotlib.patches import Polygon
    ax.add_patch(Polygon(pts, facecolor=color, edgecolor=border, linewidth=1.5))
    ax.text(x+w/2, y+h/2, text, ha='center', va='center',
            fontsize=8, fontweight='bold', color=tc, fontfamily='monospace')

def arrow(x1, y1, x2, y2, label='', color='#6b7280'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=2))
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx + 0.15, my, label, fontsize=7, color=color, fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.08', facecolor='white', edgecolor='none'))

# Title
ax.text(7, 6.7, '3-Layer Detection Pipeline', ha='center', fontsize=16,
        fontweight='bold', color=C_TEXT, fontfamily='monospace')
ax.text(7, 6.35, 'Real-time deployment (Stage 1 standalone, no Stage 2 RF)',
        ha='center', fontsize=8.5, color=C_SUB, fontfamily='monospace')

# ── Input: uLSTM output ──
box(0.3, 4.5, 2.5, 1.3, '#ede9fe', '#7c3aed', 'uLSTM Output', [
    'prob = sigmoid(logit)',
    'per chunk (100 events)',
], '#6d28d9')

# ── Layer 1: Threshold ──
diamond(3.5, 4.5, 2.2, 1.3, '#f59e0b', '#d97706', 'L1: prob\n>= 0.85?')

arrow(2.8, 5.15, 3.5, 5.15)

# Yes path
arrow(5.7, 5.15, 6.5, 5.15, 'YES', '#16a34a')

# No path
arrow(4.6, 4.5, 4.6, 3.8, 'NO', '#dc2626')
box(3.5, 3.0, 2.2, 0.7, '#f3f4f6', '#9ca3af', 'Continue', [
    'wait next chunk',
], '#6b7280')

# ── Layer 2: Sustained ──
diamond(6.5, 4.5, 2.5, 1.3, '#f59e0b', '#d97706', 'L2: sustained\n3 chunks?')

# Yes path
arrow(9.0, 5.15, 9.8, 5.15, 'YES', '#16a34a')

# No path
arrow(7.75, 4.5, 7.75, 3.8, 'NO', '#dc2626')
box(6.6, 3.0, 2.3, 0.7, '#f3f4f6', '#9ca3af', 'Reset counter', [
    'consecutive_high = 0',
], '#6b7280')

# ── Layer 3: Heuristic ──
box(9.8, 4.2, 3.8, 1.8, '#fef3c7', '#d97706', 'L3: Heuristic Check', [
    'trusted process name: -0.3',
    'system binary (/usr/bin): -0.3',
    'user data path (/home): +0.1',
    'ransom extension: +0.2',
], '#92400e')

# Score check
diamond(9.8, 2.2, 3.8, 1.3, '#f59e0b', '#d97706', 'adjusted score\n>= 0.85?')

arrow(11.7, 4.2, 11.7, 3.5)

# ── ALERT ──
box(0.5, 0.5, 4.5, 1.3, '#fee2e2', '#dc2626', 'ALERT', [
    'SIGSTOP (quarantine)',
    'Log files (4 categories) + dashboard',
], '#991b1b')

# ── SUPPRESS ──
box(9.0, 0.5, 4.5, 1.3, '#dcfce7', '#16a34a', 'SUPPRESS', [
    'Log once, mark as handled',
    'Stop monitoring this PID',
], '#15803d')

# Yes → ALERT
arrow(9.8, 2.85, 5.0, 1.8, 'YES → ALERT', '#dc2626')

# No → SUPPRESS
arrow(13.6, 2.85, 13.6, 1.8, 'NO', '#16a34a')
arrow(13.6, 1.8, 13.5, 1.8)

# ── Example annotation ──
ax.add_patch(FancyBboxPatch((0.3, 2.2), 3.0, 1.5, boxstyle="round,pad=0.08",
                             facecolor='#faf5ff', edgecolor='#c4b5fd', linewidth=1))
ax.text(1.8, 3.45, 'Example', ha='center', fontsize=8, fontweight='bold',
        color='#7c3aed', fontfamily='monospace')
ax.text(1.8, 3.15, 'BlackBasta: prob=0.98', ha='center', fontsize=7,
        color=C_SUB, fontfamily='monospace')
ax.text(1.8, 2.9, 'L1: 0.98 >= 0.85 PASS', ha='center', fontsize=7,
        color='#16a34a', fontfamily='monospace')
ax.text(1.8, 2.65, 'L2: 3/3 sustained PASS', ha='center', fontsize=7,
        color='#16a34a', fontfamily='monospace')
ax.text(1.8, 2.4, 'L3: user path +0.1 PASS', ha='center', fontsize=7,
        color='#16a34a', fontfamily='monospace')

ax.add_patch(FancyBboxPatch((5.5, 2.2), 3.0, 1.0, boxstyle="round,pad=0.08",
                             facecolor='#f0fdf4', edgecolor='#86efac', linewidth=1))
ax.text(7.0, 2.95, 'Example', ha='center', fontsize=8, fontweight='bold',
        color='#16a34a', fontfamily='monospace')
ax.text(7.0, 2.65, 'dpkg: prob=1.0 but', ha='center', fontsize=7,
        color=C_SUB, fontfamily='monospace')
ax.text(7.0, 2.4, 'system binary -0.3 → SUPPRESS', ha='center', fontsize=7,
        color='#dc2626', fontfamily='monospace')

plt.tight_layout()
out = 'D:/MyProject/thesis/figures/fig_detection_pipeline.png'
plt.savefig(out, dpi=200, bbox_inches='tight', facecolor='#ffffff')
print(f'[OK] Saved: {out}')
