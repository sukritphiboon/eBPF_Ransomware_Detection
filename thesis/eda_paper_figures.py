# thesis/eda_paper_figures.py
# EDA figures for TRACE paper
# Generates 8 publication-quality figures from dataset_final_for_ai/
#
# [OK] No emoji — ASCII tags only (Windows cp874 compatibility)
# [OK] Strategic sampling — does not load all 794M events
# [OK] Saves PNG (300 dpi) to thesis/figures/eda/

import os
import gc
import glob
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import seaborn as sns
from collections import defaultdict

warnings.filterwarnings('ignore')

# ── [CONFIG] ──────────────────────────────────────────────────────────────────
DATASET_DIR  = r'D:\MyProject\dataset_final_for_ai'
OUTPUT_DIR   = r'D:\MyProject\thesis\figures\eda'
SAMPLE_PER_FILE = 30_000   # rows sampled per parquet (memory guard)
RANDOM_SEED     = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── [COLOR PALETTE] ──────────────────────────────────────────────────────────
FAMILIES = [
    'Akira', 'BlackBasta', 'Guunra', 'HelloKitty', 'IceFire',
    'Lockbit', 'Monti', 'Nitrogen', 'RansomEXX', 'Sodinokibi'
]
BENIGN_LABEL = 'Benign'
ALL_LABELS   = [BENIGN_LABEL] + FAMILIES

# Colorblind-friendly palette (tab10 base)
PALETTE = {
    'Benign':     '#4e79a7',
    'Akira':      '#f28e2b',
    'BlackBasta': '#e15759',
    'Guunra':     '#76b7b2',
    'HelloKitty': '#59a14f',
    'IceFire':    '#edc948',
    'Lockbit':    '#b07aa1',
    'Monti':      '#ff9da7',
    'Nitrogen':   '#9c755f',
    'RansomEXX':  '#bab0ac',
    'Sodinokibi': '#d4a6c8',
}

OPCODE_READ   = 2
OPCODE_WRITE  = 1
OPCODE_RENAME = 5

# Publication style
plt.rcParams.update({
    'font.family':      'serif',
    'font.size':        11,
    'axes.titlesize':   13,
    'axes.labelsize':   11,
    'xtick.labelsize':  9,
    'ytick.labelsize':  9,
    'legend.fontsize':  9,
    'figure.dpi':       150,
    'savefig.dpi':      300,
    'savefig.bbox':     'tight',
})


# ── [HELPERS] ─────────────────────────────────────────────────────────────────
def get_family_from_path(filepath):
    """Extract family name from parquet path."""
    parts = filepath.replace('\\', '/').split('/')
    # dataset_final_for_ai/{family}/RUN_*/recording.parquet
    # or dataset_final_for_ai/Benign_Only/*.parquet
    for i, p in enumerate(parts):
        if p == 'dataset_final_for_ai' and i + 1 < len(parts):
            fam = parts[i + 1]
            return fam
    return 'Unknown'


def get_run_type(filepath):
    """Extract run type: Ransomware / Mixed / Benign."""
    fp = filepath.replace('\\', '/')
    if 'Benign_Only' in fp:
        return 'Benign'
    basename = os.path.basename(os.path.dirname(fp))
    if 'MIXED' in basename.upper():
        return 'Mixed'
    elif 'BENIGN' in basename.upper():
        return 'Benign'
    else:
        return 'Ransomware'


def discover_files():
    """Return list of (filepath, family, run_type) for all recording.parquet files."""
    pattern = os.path.join(DATASET_DIR, '**', '*.parquet')
    all_files = glob.glob(pattern, recursive=True)
    records = []
    for f in all_files:
        bn = os.path.basename(f)
        if bn in ('process_tree.parquet', 'biosnoop_block_io.parquet'):
            continue
        fam  = get_family_from_path(f)
        rtype = get_run_type(f)
        records.append({'path': f, 'family': fam, 'run_type': rtype})
    return records


def compute_war_rar(df):
    """
    Compute WaR and RaR per row from opcode sequence.
    WaR = previous event was READ (opcode 0 after remap) AND current is WRITE (1)
    RaR = previous event was READ AND current is READ
    Sensor emits READ=2 -> remap to 0 first.
    """
    ops = df['OpCode'].values.copy().astype(np.int64)
    ops[ops == 2] = 0   # remap sensor READ=2 -> 0
    prev = np.empty_like(ops)
    prev[0] = ops[0]; prev[1:] = ops[:-1]
    df = df.copy()
    df['WaR'] = ((prev == 0) & (ops == 1)).astype(np.int8)
    df['RaR'] = ((prev == 0) & (ops == 0)).astype(np.int8)
    return df


def sample_file(filepath, n=SAMPLE_PER_FILE, seed=RANDOM_SEED):
    """Load and sample a parquet file. Returns None on error."""
    cols = ['Timestamp', 'Process ID', 'OpCode',
            'Size (Bytes)', 'Offset (Bytes)', 'Label']
    try:
        df = pd.read_parquet(filepath, columns=cols)
        # Compute WaR/RaR from opcode sequence BEFORE sampling
        # (sampling would break sequential dependency)
        df = compute_war_rar(df)
        if len(df) > n:
            df = df.sample(n=n, random_state=seed)
        return df
    except Exception as e:
        print(f'  [WARN] skip {os.path.basename(filepath)}: {e}')
        return None


def load_dataset_sampled(file_records, families=None):
    """
    Load sampled data for all files, tagging family and run_type.
    Returns a single DataFrame.
    """
    frames = []
    for rec in file_records:
        if families and rec['family'] not in families and rec['family'] != 'Benign_Only':
            continue
        df = sample_file(rec['path'])
        if df is None or len(df) == 0:
            continue
        df['family']   = rec['family']
        df['run_type'] = rec['run_type']
        # Normalize Benign_Only family label
        if df['family'].iloc[0] == 'Benign_Only':
            df['family'] = BENIGN_LABEL
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    result = pd.concat(frames, ignore_index=True)
    del frames; gc.collect()
    return result


# ── [FIGURE 1: Dataset Composition] ───────────────────────────────────────────
def fig1_dataset_composition(file_records):
    """Stacked bar: number of recording files per family, colored by run type."""
    print('[FIG1] Dataset composition...')

    counts = defaultdict(lambda: defaultdict(int))
    for rec in file_records:
        fam = rec['family'] if rec['family'] != 'Benign_Only' else BENIGN_LABEL
        counts[fam][rec['run_type']] += 1

    families_ordered = [BENIGN_LABEL] + FAMILIES
    run_types = ['Benign', 'Ransomware', 'Mixed']
    rt_colors = {'Benign': '#4e79a7', 'Ransomware': '#e15759', 'Mixed': '#f28e2b'}

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bottoms = np.zeros(len(families_ordered))
    for rt in run_types:
        vals = [counts[f].get(rt, 0) for f in families_ordered]
        bars = ax.bar(families_ordered, vals, bottom=bottoms,
                      color=rt_colors[rt], label=rt, edgecolor='white', linewidth=0.5)
        # Annotate non-zero
        for i, (v, b) in enumerate(zip(vals, bottoms)):
            if v > 0:
                ax.text(i, b + v / 2, str(v), ha='center', va='center',
                        fontsize=8, color='white', fontweight='bold')
        bottoms += np.array(vals, dtype=float)

    ax.set_xlabel('Family')
    ax.set_ylabel('Number of recording files')
    ax.set_title('Figure 1: Dataset Composition by Family and Run Type')
    ax.legend(title='Run Type', loc='upper right')
    ax.tick_params(axis='x', rotation=30)
    ax.set_ylim(0, max(bottoms) * 1.15)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, 'fig1_dataset_composition.png')
    plt.savefig(out); plt.close()
    print(f'  [SAVE] {out}')


# ── [FIGURE 2: OpCode Distribution per Family] ────────────────────────────────
def fig2_opcode_distribution(df):
    """Normalized stacked bar: READ / WRITE / RENAME fraction per family."""
    print('[FIG2] OpCode distribution...')

    opcode_map = {OPCODE_READ: 'READ', OPCODE_WRITE: 'WRITE', OPCODE_RENAME: 'RENAME'}
    df2 = df.copy()
    df2['op_label'] = df2['OpCode'].map(opcode_map).fillna('OTHER')

    # Compute fractions per family
    families_ordered = [BENIGN_LABEL] + FAMILIES
    frac = {}
    for fam in families_ordered:
        sub = df2[df2['family'] == fam]
        if len(sub) == 0:
            frac[fam] = {'READ': 0, 'WRITE': 0, 'RENAME': 0, 'OTHER': 0}
            continue
        total = len(sub)
        frac[fam] = {op: (sub['op_label'] == op).sum() / total
                     for op in ['READ', 'WRITE', 'RENAME', 'OTHER']}

    op_colors = {'READ': '#4e79a7', 'WRITE': '#e15759',
                 'RENAME': '#59a14f', 'OTHER': '#bab0ac'}
    ops = ['READ', 'WRITE', 'RENAME', 'OTHER']

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bottoms = np.zeros(len(families_ordered))
    for op in ops:
        vals = [frac[f][op] * 100 for f in families_ordered]
        ax.bar(families_ordered, vals, bottom=bottoms,
               color=op_colors[op], label=op, edgecolor='white', linewidth=0.5)
        for i, (v, b) in enumerate(zip(vals, bottoms)):
            if v > 2:
                ax.text(i, b + v / 2, f'{v:.0f}%', ha='center', va='center',
                        fontsize=7, color='white', fontweight='bold')
        bottoms += np.array(vals)

    ax.set_xlabel('Family')
    ax.set_ylabel('Percentage of events (%)')
    ax.set_title('Figure 2: I/O OpCode Distribution per Family')
    ax.legend(title='OpCode', loc='upper right', ncol=2)
    ax.tick_params(axis='x', rotation=30)
    ax.set_ylim(0, 110)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, 'fig2_opcode_distribution.png')
    plt.savefig(out); plt.close()
    print(f'  [SAVE] {out}')


# ── [FIGURE 3: Write Size Distribution per Family] ────────────────────────────
def fig3_write_size_distribution(df):
    """Box plot of WRITE sizes per family (log scale)."""
    print('[FIG3] Write size distribution...')

    writes = df[df['OpCode'] == OPCODE_WRITE].copy()
    writes = writes[writes['Size (Bytes)'] > 0]

    families_ordered = [BENIGN_LABEL] + FAMILIES
    data_by_family = []
    for fam in families_ordered:
        sub = writes[writes['family'] == fam]['Size (Bytes)']
        data_by_family.append(sub.values if len(sub) > 0 else np.array([1]))

    fig, ax = plt.subplots(figsize=(11, 5))
    bp = ax.boxplot(data_by_family, patch_artist=True, notch=False,
                    showfliers=True, flierprops=dict(marker='.', markersize=2, alpha=0.3))

    for patch, fam in zip(bp['boxes'], families_ordered):
        patch.set_facecolor(PALETTE[fam])
        patch.set_alpha(0.8)
    for median in bp['medians']:
        median.set_color('black')
        median.set_linewidth(1.5)

    ax.set_yscale('log')
    ax.set_xticks(range(1, len(families_ordered) + 1))
    ax.set_xticklabels(families_ordered, rotation=30, ha='right')
    ax.set_xlabel('Family')
    ax.set_ylabel('Write size (bytes, log scale)')
    ax.set_title('Figure 3: Write Size Distribution per Family')

    # Annotate BlackBasta fixed-size pattern
    bb_idx = families_ordered.index('BlackBasta') + 1
    ax.annotate('Fixed\n8,191 B', xy=(bb_idx, 8191),
                 xytext=(bb_idx + 1.2, 8191 * 3),
                 arrowprops=dict(arrowstyle='->', color='#e15759'),
                 fontsize=8, color='#e15759')

    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, 'fig3_write_size_distribution.png')
    plt.savefig(out); plt.close()
    print(f'  [SAVE] {out}')


# ── [FIGURE 4: WaR and RaR Rates per Family] ──────────────────────────────────
def fig4_war_rar_rates(df):
    """Grouped bar: WaR rate and RaR rate per family vs benign baseline."""
    print('[FIG4] WaR/RaR rates...')

    families_ordered = [BENIGN_LABEL] + FAMILIES
    war_rates, rar_rates = [], []
    for fam in families_ordered:
        sub = df[df['family'] == fam]
        n   = len(sub)
        war_rates.append(sub['WaR'].sum() / n * 100 if n > 0 else 0)
        rar_rates.append(sub['RaR'].sum() / n * 100 if n > 0 else 0)

    x   = np.arange(len(families_ordered))
    w   = 0.38
    fig, ax = plt.subplots(figsize=(11, 4.5))
    b1 = ax.bar(x - w/2, war_rates, w, label='WaR (Write-after-Read)',
                color='#e15759', edgecolor='white', linewidth=0.5)
    b2 = ax.bar(x + w/2, rar_rates, w, label='RaR (Read-after-Read)',
                color='#4e79a7', edgecolor='white', linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(families_ordered, rotation=30, ha='right')
    ax.set_xlabel('Family')
    ax.set_ylabel('Rate (% of all events)')
    ax.set_title('Figure 4: Write-after-Read (WaR) and Read-after-Read (RaR) Rates per Family')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # Highlight benign baseline
    ax.axvline(x=0.5, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, 'fig4_war_rar_rates.png')
    plt.savefig(out); plt.close()
    print(f'  [SAVE] {out}')


# ── [FIGURE 5: RENAME Rate per Family] ────────────────────────────────────────
def fig5_rename_rate(df):
    """Bar chart: RENAME events as % of total, per family."""
    print('[FIG5] RENAME rate...')

    families_ordered = [BENIGN_LABEL] + FAMILIES
    rename_rates = []
    for fam in families_ordered:
        sub = df[df['family'] == fam]
        n   = len(sub)
        rename_rates.append(
            (sub['OpCode'] == OPCODE_RENAME).sum() / n * 100 if n > 0 else 0
        )

    fig, ax = plt.subplots(figsize=(10, 4))
    colors = [PALETTE[f] for f in families_ordered]
    bars = ax.bar(families_ordered, rename_rates, color=colors,
                  edgecolor='white', linewidth=0.5)

    # Annotate BlackBasta (selective encryption = near-zero RENAME)
    for i, (fam, rate) in enumerate(zip(families_ordered, rename_rates)):
        if rate > 0.01:
            ax.text(i, rate + 0.005, f'{rate:.2f}%', ha='center',
                    va='bottom', fontsize=7, rotation=45)

    ax.set_xlabel('Family')
    ax.set_ylabel('RENAME events (% of total)')
    ax.set_title('Figure 5: RENAME Rate per Family\n'
                 '(BlackBasta near-zero -- explains Stage 2 RF limitation)')
    ax.axhline(y=rename_rates[0], color='#4e79a7', linestyle='--',
               linewidth=1.0, alpha=0.7, label=f'Benign baseline ({rename_rates[0]:.3f}%)')
    ax.legend(fontsize=9)
    ax.tick_params(axis='x', rotation=30)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, 'fig5_rename_rate.png')
    plt.savefig(out); plt.close()
    print(f'  [SAVE] {out}')


# ── [FIGURE 6: I/O Velocity per Family] ───────────────────────────────────────
def fig6_io_velocity(file_records):
    """Box plot: events-per-second per process, per family."""
    print('[FIG6] I/O velocity...')

    families_ordered = [BENIGN_LABEL] + FAMILIES
    velocity_by_family = {f: [] for f in families_ordered}

    cols = ['Timestamp', 'Process ID', 'Label']
    for rec in file_records:
        fam = rec['family'] if rec['family'] != 'Benign_Only' else BENIGN_LABEL
        if fam not in velocity_by_family:
            continue
        try:
            df = pd.read_parquet(rec['path'], columns=cols)
        except Exception:
            continue

        # Events per second per process
        for pid, grp in df.groupby('Process ID'):
            duration = grp['Timestamp'].max() - grp['Timestamp'].min()
            if duration > 0.1:
                eps = len(grp) / duration
                velocity_by_family[fam].append(eps)
        del df; gc.collect()

    data_by_family = [
        np.array(velocity_by_family[f]) if velocity_by_family[f] else np.array([1])
        for f in families_ordered
    ]

    fig, ax = plt.subplots(figsize=(11, 5))
    bp = ax.boxplot(data_by_family, patch_artist=True, showfliers=False)
    for patch, fam in zip(bp['boxes'], families_ordered):
        patch.set_facecolor(PALETTE[fam]); patch.set_alpha(0.8)
    for median in bp['medians']:
        median.set_color('black'); median.set_linewidth(1.5)

    ax.set_yscale('log')
    ax.set_xticks(range(1, len(families_ordered) + 1))
    ax.set_xticklabels(families_ordered, rotation=30, ha='right')
    ax.set_xlabel('Family')
    ax.set_ylabel('I/O events per second (log scale)')
    ax.set_title('Figure 6: I/O Velocity Distribution per Process per Family\n'
                 '(outliers removed for clarity)')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, 'fig6_io_velocity.png')
    plt.savefig(out); plt.close()
    print(f'  [SAVE] {out}')


# ── [FIGURE 7: Mixed Workload I/O Timeline] ───────────────────────────────────
def fig7_mixed_workload_timeline(file_records):
    """
    Time-series of I/O events in a Mixed run, colored by label (benign vs malware).
    Shows how benign and ransomware I/O interleave.
    """
    print('[FIG7] Mixed workload timeline...')

    # Find one Mixed run per family (prefer Akira for visibility)
    target_families = ['Akira', 'BlackBasta', 'Lockbit']
    mixed_files = [r for r in file_records
                   if r['run_type'] == 'Mixed' and r['family'] in target_families]

    if not mixed_files:
        print('  [WARN] No mixed files found, skipping fig7')
        return

    fig, axes = plt.subplots(len(target_families), 1,
                             figsize=(11, 3.5 * len(target_families)), sharex=False)
    if len(target_families) == 1:
        axes = [axes]

    shown = {}
    for rec in mixed_files:
        fam = rec['family']
        if fam in shown:
            continue
        shown[fam] = True

        cols = ['Timestamp', 'Process ID', 'OpCode', 'Size (Bytes)', 'Label']
        try:
            df = pd.read_parquet(rec['path'], columns=cols)
        except Exception:
            continue

        df = df.sort_values('Timestamp')
        df['Timestamp'] -= df['Timestamp'].min()

        # Bin into 0.5-second windows
        bin_size = 0.5
        df['bin'] = (df['Timestamp'] // bin_size).astype(int)
        agg = df.groupby(['bin', 'Label']).size().unstack(fill_value=0)
        t = agg.index * bin_size

        ax_idx = target_families.index(fam)
        ax = axes[ax_idx]

        if 0 in agg.columns:
            ax.fill_between(t, agg[0], alpha=0.6, color='#4e79a7', label='Benign')
        if 1 in agg.columns:
            ax.fill_between(t, agg[1], alpha=0.7, color='#e15759', label='Ransomware')

        ax.set_title(f'{fam} — Mixed Workload I/O Timeline')
        ax.set_ylabel('Events / 0.5s bin')
        ax.legend(loc='upper right')
        ax.grid(alpha=0.3)

        del df; gc.collect()

    axes[-1].set_xlabel('Time (seconds)')
    plt.suptitle('Figure 7: Benign vs Ransomware I/O Interleaving in Mixed Workloads',
                 y=1.01, fontsize=12)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, 'fig7_mixed_workload_timeline.png')
    plt.savefig(out); plt.close()
    print(f'  [SAVE] {out}')


# ── [FIGURE 8: Behavioral Fingerprint Radar] ──────────────────────────────────
def fig8_behavioral_radar(df):
    """
    Radar (spider) chart: normalized behavioral metrics per family.
    Dimensions: Write_ratio, RENAME_rate, WaR_rate, RaR_rate,
                log_median_write_size, Write_size_entropy
    """
    print('[FIG8] Behavioral radar chart...')

    families_ordered = FAMILIES + [BENIGN_LABEL]
    dimensions = ['Write\nRatio', 'RENAME\nRate', 'WaR\nRate',
                  'RaR\nRate', 'Write Size\n(log)', 'Size\nEntropy']

    def compute_metrics(sub):
        n = len(sub)
        if n == 0:
            return [0] * 6
        writes = sub[sub['OpCode'] == OPCODE_WRITE]['Size (Bytes)']
        write_ratio  = (sub['OpCode'] == OPCODE_WRITE).sum() / n
        rename_rate  = (sub['OpCode'] == OPCODE_RENAME).sum() / n
        war_rate     = sub['WaR'].sum() / n
        rar_rate     = sub['RaR'].sum() / n
        med_size     = np.log1p(writes.median()) if len(writes) > 0 else 0
        # Shannon entropy of write size distribution
        if len(writes) > 10:
            counts, _ = np.histogram(np.log1p(writes), bins=20)
            counts = counts[counts > 0]
            probs = counts / counts.sum()
            entropy = -np.sum(probs * np.log2(probs))
        else:
            entropy = 0
        return [write_ratio, rename_rate, war_rate, rar_rate, med_size, entropy]

    raw = {}
    for fam in families_ordered:
        sub = df[df['family'] == fam]
        raw[fam] = compute_metrics(sub)

    # Normalize each dimension to [0, 1]
    raw_arr = np.array([raw[f] for f in families_ordered])
    mins = raw_arr.min(axis=0)
    maxs = raw_arr.max(axis=0)
    rng  = maxs - mins
    rng[rng == 0] = 1
    norm = (raw_arr - mins) / rng

    n_dim = len(dimensions)
    angles = np.linspace(0, 2 * np.pi, n_dim, endpoint=False).tolist()
    angles += angles[:1]

    # Split into 2 subplots for readability
    half   = len(families_ordered) // 2 + 1
    groups = [families_ordered[:half], families_ordered[half:]]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6),
                             subplot_kw=dict(polar=True))

    for ax, grp in zip(axes, groups):
        for fam in grp:
            idx  = families_ordered.index(fam)
            vals = norm[idx].tolist() + [norm[idx][0]]
            ax.plot(angles, vals, 'o-', linewidth=1.8,
                    color=PALETTE[fam], label=fam)
            ax.fill(angles, vals, alpha=0.08, color=PALETTE[fam])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(dimensions, size=9)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(['0.25', '0.50', '0.75', '1.00'], size=7)
        ax.set_ylim(0, 1)
        ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), fontsize=8)
        ax.grid(alpha=0.3)

    plt.suptitle('Figure 8: Behavioral Fingerprint Radar Chart per Family\n'
                 '(all metrics normalized 0-1)', fontsize=12)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, 'fig8_behavioral_radar.png')
    plt.savefig(out); plt.close()
    print(f'  [SAVE] {out}')


# ── [BONUS: Offset Distribution CDF] ──────────────────────────────────────────
def fig9_offset_cdf(df):
    """
    CDF of write offset per family (normalized by max offset).
    Shows partial encryption: BlackBasta writes only at low offsets.
    """
    print('[FIG9] Offset CDF...')

    writes = df[df['OpCode'] == OPCODE_WRITE].copy()
    writes = writes[writes['Offset (Bytes)'] >= 0]

    fig, ax = plt.subplots(figsize=(10, 5))
    families_ordered = [BENIGN_LABEL] + FAMILIES

    for fam in families_ordered:
        sub = writes[writes['family'] == fam]['Offset (Bytes)']
        if len(sub) < 10:
            continue
        # Normalize offset to [0, 1]
        max_off = sub.quantile(0.99)
        if max_off <= 0:
            continue
        sub_norm = (sub / max_off).clip(0, 1)
        sorted_vals = np.sort(sub_norm)
        cdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)
        ax.plot(sorted_vals, cdf, color=PALETTE[fam],
                label=fam, linewidth=1.5, alpha=0.85)

    ax.set_xlabel('Normalized offset (0 = file start, 1 = P99 max offset)')
    ax.set_ylabel('Cumulative probability')
    ax.set_title('Figure 9: CDF of Write Offset per Family\n'
                 '(steep curve near 0 = partial/selective encryption)')
    ax.legend(ncol=2, fontsize=8, loc='lower right')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, 'fig9_offset_cdf.png')
    plt.savefig(out); plt.close()
    print(f'  [SAVE] {out}')


# ── [MAIN] ────────────────────────────────────────────────────────────────────
def main():
    print('[START] TRACE EDA Figure Generator')
    print(f'  Dataset : {DATASET_DIR}')
    print(f'  Output  : {OUTPUT_DIR}')
    print()

    # Discover all files
    print('[DIR] Discovering files...')
    file_records = discover_files()
    print(f'  Found {len(file_records)} files')

    # Figure 1 — metadata only, no full load needed
    fig1_dataset_composition(file_records)

    # Load sampled data for figures 2-5, 8, 9
    print('\n[LOG] Loading sampled data (~30K rows per file)...')
    df = load_dataset_sampled(file_records)
    print(f'  Loaded {len(df):,} rows total')
    print()

    fig2_opcode_distribution(df)
    fig3_write_size_distribution(df)
    fig4_war_rar_rates(df)
    fig5_rename_rate(df)
    fig8_behavioral_radar(df)
    fig9_offset_cdf(df)

    del df; gc.collect()

    # Figures that need full file reads (velocity, timeline)
    fig6_io_velocity(file_records)
    fig7_mixed_workload_timeline(file_records)

    print(f'\n[DONE] All figures saved to: {OUTPUT_DIR}')
    print('  fig1_dataset_composition.png')
    print('  fig2_opcode_distribution.png')
    print('  fig3_write_size_distribution.png')
    print('  fig4_war_rar_rates.png')
    print('  fig5_rename_rate.png')
    print('  fig6_io_velocity.png')
    print('  fig7_mixed_workload_timeline.png')
    print('  fig8_behavioral_radar.png')
    print('  fig9_offset_cdf.png')


if __name__ == '__main__':
    main()
