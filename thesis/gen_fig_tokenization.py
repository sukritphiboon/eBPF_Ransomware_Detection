"""
Generate 10-bit Tokenization Layout diagram.
Shows Token1 + Token2 bit structure with field labels.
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

def bit_box(x, y, w, h, color, border, label, bits, desc=''):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03",
                                 facecolor=color, edgecolor=border, linewidth=1.5))
    ax.text(x + w/2, y + h/2 + 0.08, label, ha='center', va='center',
            fontsize=9, fontweight='bold', color='white', fontfamily='monospace')
    ax.text(x + w/2, y + h/2 - 0.18, f'({bits}b)', ha='center', va='center',
            fontsize=7, color='white', fontfamily='monospace', alpha=0.8)
    if desc:
        ax.text(x + w/2, y - 0.15, desc, ha='center', va='top',
                fontsize=6.5, color=C_SUB, fontfamily='monospace')

# Title
ax.text(7, 6.7, '10-bit Tokenization Layout', ha='center', fontsize=16,
        fontweight='bold', color=C_TEXT, fontfamily='monospace')
ax.text(7, 6.35, 'Each I/O event encodes into 2 tokens (VOCAB_SIZE = 1,024)',
        ha='center', fontsize=8.5, color=C_SUB, fontfamily='monospace')

# ── I/O Event (input) ──
ax.add_patch(FancyBboxPatch((1, 5.2), 12, 0.8, boxstyle="round,pad=0.08",
                             facecolor='#f0fdf4', edgecolor='#16a34a', linewidth=1.5))
ax.text(7, 5.6, 'I/O Event:  timestamp=1000ms  |  opcode=WRITE(1)  |  size=8191B  |  offset=4096B',
        ha='center', fontsize=8.5, color='#15803d', fontfamily='monospace', fontweight='bold')

ax.annotate('', xy=(7, 4.95), xytext=(7, 5.2),
            arrowprops=dict(arrowstyle='->', color='#16a34a', lw=2))
ax.text(7.5, 5.05, 'tokenize', fontsize=7, color='#16a34a', fontfamily='monospace')

# ── Token 1 ──
ax.text(1.0, 4.75, 'Token1 (temporal + type)', fontsize=10, fontweight='bold',
        color='#1e40af', fontfamily='monospace')

y1 = 3.8
h = 0.7
# bit 9: index
bit_box(1.0, y1, 1.0, h, '#94a3b8', '#64748b', 'idx', '1', '0 (Token1)')
# bit 8-5: delta_t
bit_box(2.1, y1, 3.2, h, '#2563eb', '#1d4ed8', 'delta_t', '4', 'floor(log2(ms+1))\nclamped [0,15]')
# bit 4-1: size_q
bit_box(5.4, y1, 3.2, h, '#7c3aed', '#6d28d9', 'size_q', '4', 'floor(log2(bytes+1))\nclamped [0,15]')
# bit 0: opcode_q
bit_box(8.7, y1, 1.5, h, '#dc2626', '#b91c1c', 'op_q', '1', 'READ=0\nWRITE=1')

# Bit numbers
for i, (x, label) in enumerate([(1.0, 'bit 9'), (2.1, 'bits 8-5'), (5.4, 'bits 4-1'), (8.7, 'bit 0')]):
    ax.text(x + [1.0, 3.2, 3.2, 1.5][i]/2, y1 + h + 0.08, label,
            ha='center', fontsize=6, color='#9ca3af', fontfamily='monospace')

# Token value example
ax.add_patch(FancyBboxPatch((10.5, y1), 3.0, h, boxstyle="round,pad=0.05",
                             facecolor='#f8fafc', edgecolor='#cbd5e1', linewidth=1))
ax.text(12.0, y1 + h/2 + 0.1, 'Example:', ha='center', fontsize=7,
        color='#64748b', fontfamily='monospace')
ax.text(12.0, y1 + h/2 - 0.15, '0|1001|1100|1 = 409', ha='center', fontsize=8,
        color=C_TEXT, fontfamily='monospace', fontweight='bold')

# ── Token 2 ──
ax.text(1.0, 2.65, 'Token2 (spatial + behavioral)', fontsize=10, fontweight='bold',
        color='#1e40af', fontfamily='monospace')

y2 = 1.7
# bit 9: index
bit_box(1.0, y2, 1.0, h, '#94a3b8', '#64748b', 'idx', '1', '1 (Token2)')
# bit 8-5: offset_msb
bit_box(2.1, y2, 3.2, h, '#0891b2', '#0e7490', 'off_msb', '4', '(offset/4096)>>2\nmasked 4 bits')
# bit 4-3: offset_lsb
bit_box(5.4, y2, 1.6, h, '#0d9488', '#0f766e', 'off_lsb', '2', '(offset/4096)&3')
# bit 2: RENAME
bit_box(7.1, y2, 1.2, h, '#d97706', '#b45309', 'REN', '1', 'RENAME\nflag')
# bit 1: WaR
bit_box(8.4, y2, 1.0, h, '#e11d48', '#be123c', 'WaR', '1', 'Write\nafter Read')
# bit 0: RaR
bit_box(9.5, y2, 1.0, h, '#9333ea', '#7e22ce', 'RaR', '1', 'Read\nafter Read')

for i, (x, w, label) in enumerate([
    (1.0, 1.0, 'bit 9'), (2.1, 3.2, 'bits 8-5'), (5.4, 1.6, 'bits 4-3'),
    (7.1, 1.2, 'bit 2'), (8.4, 1.0, 'bit 1'), (9.5, 1.0, 'bit 0')]):
    ax.text(x + w/2, y2 + h + 0.08, label,
            ha='center', fontsize=6, color='#9ca3af', fontfamily='monospace')

# Token value example
ax.add_patch(FancyBboxPatch((10.5, y2), 3.0, h, boxstyle="round,pad=0.05",
                             facecolor='#f8fafc', edgecolor='#cbd5e1', linewidth=1))
ax.text(12.0, y2 + h/2 + 0.1, 'Example:', ha='center', fontsize=7,
        color='#64748b', fontfamily='monospace')
ax.text(12.0, y2 + h/2 - 0.15, '1|0000|01|000 = 520', ha='center', fontsize=8,
        color=C_TEXT, fontfamily='monospace', fontweight='bold')

# ── Summary bar ──
ax.add_patch(FancyBboxPatch((1.0, 0.3), 12.0, 0.8, boxstyle="round,pad=0.08",
                             facecolor='#f0f9ff', edgecolor='#93c5fd', linewidth=1.5))
ax.text(7, 0.7, '20 bits total  |  All bits active after opcode remap  |  2 tokens per event  |  VOCAB = 1,024',
        ha='center', fontsize=8.5, color='#1e40af', fontfamily='monospace', fontweight='bold')

plt.tight_layout()
out = 'D:/MyProject/thesis/figures/fig_tokenization_layout.png'
plt.savefig(out, dpi=200, bbox_inches='tight', facecolor='#ffffff')
print(f'[OK] Saved: {out}')
