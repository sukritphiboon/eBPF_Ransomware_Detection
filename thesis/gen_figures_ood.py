"""
Generate OOD evaluation figures for Chapter 4 (CLEAR Section 6 methodology).
Reads: ML_Pipeline/logs/ood_clear_results_*.json (auto-detect latest)
Output: thesis/figures/ood_id_vs_ood_comparison.png
        thesis/figures/ood_per_run_detail.png

Usage:
    python thesis/gen_figures_ood.py                          # auto-detect latest JSON
    python thesis/gen_figures_ood.py path/to/results.json     # explicit path
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import json
import glob
import os
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.facecolor': 'white',
})

# ── Locate results JSON ─────────────────────────────────────────────────────
def find_results_json(explicit_path=None):
    if explicit_path and os.path.isfile(explicit_path):
        return explicit_path

    log_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'ML_Pipeline', 'logs'
    )
    candidates = sorted(
        glob.glob(os.path.join(log_dir, 'ood_clear_results_*.json')),
        reverse=True,
    )
    if candidates:
        return candidates[0]

    return None


# ── Placeholder data (for testing before Kaggle run) ─────────────────────────
PLACEHOLDER = {
    'runs': [
        {
            'name': 'Run1', 'ood_group': 'G3',
            'ood_families': ['Nitrogen', 'RansomEXX', 'Sodinokibi'],
            'id':  {'MDR': 0.0, 'MBD3_KB': 800, 'AUC': 0.95},
            'ood': {'MDR': 5.0, 'MBD3_KB': 4000, 'AUC': 0.88},
        },
        {
            'name': 'Run2', 'ood_group': 'G2',
            'ood_families': ['IceFire', 'Lockbit', 'Monti'],
            'id':  {'MDR': 0.0, 'MBD3_KB': 800, 'AUC': 0.93},
            'ood': {'MDR': 3.0, 'MBD3_KB': 3200, 'AUC': 0.85},
        },
        {
            'name': 'Run3', 'ood_group': 'G1',
            'ood_families': ['Akira', 'BlackBasta', 'Guunra', 'HelloKitty'],
            'id':  {'MDR': 0.0, 'MBD3_KB': 800, 'AUC': 0.94},
            'ood': {'MDR': 8.0, 'MBD3_KB': 6000, 'AUC': 0.82},
        },
    ],
    'averaged': {
        'id':  {'MDR': 0.0, 'MBD3_KB': 800, 'AUC': 0.94},
        'ood': {'MDR': 5.33, 'MBD3_KB': 4400, 'AUC': 0.85},
    },
}


def load_data(path):
    if path is None:
        print('[WARN] No OOD results JSON found -- using PLACEHOLDER data for preview')
        return PLACEHOLDER, True
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f'[OK] Loaded: {path}')
    return data, False


# ── Figure 1: Averaged ID vs OOD comparison (like CLEAR Figure 4) ───────────
def gen_id_vs_ood_comparison(data, is_placeholder=False):
    avg = data['averaged']
    metrics = ['MDR', 'MBD3_KB', 'AUC']
    labels  = ['MDR (%)', 'MBD3 (KB)', 'AUC']

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    bar_w = 0.35
    colors_id  = '#2980B9'
    colors_ood = '#E74C3C'

    for ax, metric, label in zip(axes, metrics, labels):
        id_val  = avg['id'].get(metric) or 0
        ood_val = avg['ood'].get(metric) or 0

        bars = ax.bar(
            [0, 1], [id_val, ood_val],
            width=bar_w, color=[colors_id, colors_ood],
            edgecolor='white', linewidth=1.2,
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['ID (seen)', 'OOD (unseen)'], fontsize=10)
        ax.set_ylabel(label)
        ax.set_title(label, fontweight='bold', pad=10)
        ax.set_facecolor('#FAFAFA')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        for bar, val in zip(bars, [id_val, ood_val]):
            fmt = f'{val:.1f}' if metric == 'MBD3_KB' else f'{val:.2f}'
            if metric == 'MDR':
                fmt = f'{val:.1f}%'
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + ax.get_ylim()[1] * 0.02,
                fmt, ha='center', va='bottom', fontsize=10, fontweight='bold',
            )

        if metric == 'AUC':
            ax.set_ylim(0, 1.15)
        else:
            ax.set_ylim(0, max(id_val, ood_val) * 1.3 + 0.1)

    title = 'TRACE: In-Distribution vs Out-of-Distribution Performance (3-group average)'
    if is_placeholder:
        title += '\n[PLACEHOLDER DATA -- replace after Kaggle run]'
    fig.suptitle(title, fontsize=12, fontweight='bold', y=1.02)

    import matplotlib.patches as mpatches
    legend_id  = mpatches.Patch(color=colors_id,  label='In-Distribution (ID)')
    legend_ood = mpatches.Patch(color=colors_ood, label='Out-of-Distribution (OOD)')
    fig.legend(handles=[legend_id, legend_ood], loc='lower center', ncol=2,
               fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.04))

    plt.tight_layout(pad=2)
    out = os.path.join(OUT, 'ood_id_vs_ood_comparison.png')
    plt.savefig(out, dpi=160, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'[OK] Saved: {out}')


# ── Figure 2: Per-run detail (3 runs side by side) ──────────────────────────
def gen_per_run_detail(data, is_placeholder=False):
    runs = data['runs']
    n = len(runs)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    metrics = ['MDR', 'MBD3_KB', 'AUC']
    labels  = ['MDR (%)', 'MBD3 (KB)', 'AUC']
    bar_w = 0.25

    for ax, metric, label in zip(axes, metrics, labels):
        x = np.arange(n)
        id_vals  = [r['id'].get(metric, 0) or 0 for r in runs]
        ood_vals = [r['ood'].get(metric, 0) or 0 for r in runs]

        ax.bar(x - bar_w / 2, id_vals,  bar_w, label='ID',  color='#2980B9',
               edgecolor='white', linewidth=0.8)
        ax.bar(x + bar_w / 2, ood_vals, bar_w, label='OOD', color='#E74C3C',
               edgecolor='white', linewidth=0.8)

        run_labels = []
        for r in runs:
            ood_fams = r.get('ood_families', [])
            short = ', '.join(f[:3] for f in ood_fams[:3])
            if len(ood_fams) > 3:
                short += '...'
            run_labels.append(f'{r["name"]}\nOOD: {r["ood_group"]}\n({short})')

        ax.set_xticks(x)
        ax.set_xticklabels(run_labels, fontsize=8)
        ax.set_ylabel(label)
        ax.set_title(label, fontweight='bold', pad=10)
        ax.set_facecolor('#FAFAFA')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(fontsize=9, loc='upper left', framealpha=0.8)

        if metric == 'AUC':
            ax.set_ylim(0, 1.15)

    title = 'TRACE: Per-Run ID vs OOD Detail'
    if is_placeholder:
        title += '\n[PLACEHOLDER DATA]'
    fig.suptitle(title, fontsize=12, fontweight='bold', y=1.02)

    plt.tight_layout(pad=2)
    out = os.path.join(OUT, 'ood_per_run_detail.png')
    plt.savefig(out, dpi=160, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'[OK] Saved: {out}')


# ── Figure 3: LOFO all-family results (from lofo_all_families.json) ──────────
def gen_lofo_all_families():
    lofo_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'lofo_all_families.json'
    )
    if not os.path.isfile(lofo_path):
        print(f'[SKIP] LOFO all-family figure: {lofo_path} not found')
        return

    with open(lofo_path, 'r', encoding='utf-8') as f:
        lofo = json.load(f)

    families = list(lofo.keys())
    mdrs = [lofo[f]['MDR'] for f in families]
    aucs = [lofo[f]['AUC'] for f in families]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left: MDR per family
    ax = axes[0]
    colors = ['#E74C3C' if m > 0 else '#27AE60' for m in mdrs]
    bars = ax.bar(families, mdrs, color=colors, edgecolor='white', linewidth=0.8)
    ax.set_title('Figure 4.4a  MDR per Family (LOFO)', fontweight='bold', pad=10)
    ax.set_ylabel('MDR (%)')
    ax.set_ylim(0, max(mdrs) * 1.3 + 1)
    plt.setp(ax.get_xticklabels(), rotation=35, ha='right')
    for bar, val in zip(bars, mdrs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=8.5,
                fontweight='bold')
    ax.set_facecolor('#FAFAFA')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Right: AUC per family
    ax2 = axes[1]
    colors2 = ['#E74C3C' if a < 0.8 else '#F39C12' if a < 0.9 else '#27AE60'
               for a in aucs]
    bars2 = ax2.bar(families, aucs, color=colors2, edgecolor='white', linewidth=0.8)
    ax2.set_title('Figure 4.4b  AUC per Family (LOFO)', fontweight='bold', pad=10)
    ax2.set_ylabel('ROC-AUC')
    ax2.set_ylim(0, 1.15)
    plt.setp(ax2.get_xticklabels(), rotation=35, ha='right')
    for bar, val in zip(bars2, aucs):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{val:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    ax2.axhline(y=0.9, color='#F39C12', linestyle='--', linewidth=1, alpha=0.6)
    ax2.axhline(y=0.8, color='#E74C3C', linestyle='--', linewidth=1, alpha=0.4)
    ax2.set_facecolor('#FAFAFA')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    plt.tight_layout(pad=2)
    out = os.path.join(OUT, 'fig4_4_lofo_all_families.png')
    plt.savefig(out, dpi=160, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'[OK] Saved: {out}')


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    explicit = sys.argv[1] if len(sys.argv) > 1 else None
    data, is_placeholder = load_data(find_results_json(explicit))

    gen_id_vs_ood_comparison(data, is_placeholder)
    gen_per_run_detail(data, is_placeholder)
    gen_lofo_all_families()

    print('\n[OK] All OOD figures generated.')
