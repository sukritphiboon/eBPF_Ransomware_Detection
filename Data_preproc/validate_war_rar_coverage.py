"""
Validate latest-only WaR/RaR vs all-reads tracking (CLEAR-style full).
======================================================================
Measures two things:
  1. Distance metric: for each WaR=1 WRITE, how many events back is the
     matching READ? (should be small if ransomware does READ→WRITE sequentially)
  2. Capture rate: what % of WaR events found by all-reads tracking are also
     found by latest-only tracking? If >95%, latest-only is justified.

Runs on Kaggle or Colab (auto-detects paths).

Usage:
    python Data_preproc/validate_war_rar_coverage.py [--sample N] [--family FAMILY]

Output:
    results/war_rar_validation/
        coverage_summary.json       -- per-family capture rate + distance stats
        distance_histogram.png      -- distribution of READ→WRITE event distance
        capture_rate_by_family.png  -- bar chart of capture rate per family
"""

import os
import sys
import glob
import json
import time
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ====================================================================
# Path auto-detection (Kaggle / Colab / Local)
# ====================================================================
KAGGLE_PATH = '/kaggle/input/datasets/brokenin/dataset-final-for-ai/dataset_final_for_ai/dataset_final_for_ai'
COLAB_PATH  = None  # set after kagglehub download if needed
LOCAL_PATH  = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           'dataset_final_for_ai')

if os.path.isdir(KAGGLE_PATH):
    DATASET_DIR = KAGGLE_PATH
    OUTPUT_DIR  = '/kaggle/working/war_rar_validation'
elif os.path.isdir(LOCAL_PATH):
    DATASET_DIR = LOCAL_PATH
    OUTPUT_DIR  = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               'results', 'war_rar_validation')
else:
    # Try kagglehub (Colab)
    try:
        import kagglehub
        path = kagglehub.dataset_download("brokenin/dataset-final-for-ai")
        candidates = glob.glob(os.path.join(path, '**', 'dataset_final_for_ai'), recursive=True)
        DATASET_DIR = candidates[0] if candidates else path
        OUTPUT_DIR  = '/content/drive/MyDrive/war_rar_validation'
    except Exception:
        print('[ERROR] Dataset not found. Set DATASET_DIR manually.')
        sys.exit(1)

os.makedirs(OUTPUT_DIR, exist_ok=True)

ALL_FAMILIES = [
    'Akira', 'BlackBasta', 'Guunra', 'HelloKitty', 'IceFire',
    'Lockbit', 'Monti', 'Nitrogen', 'RansomEXX', 'Sodinokibi'
]
SKIP_FILES = ['process_tree', 'biosnoop_block_io']
SENSOR_READ  = 2
SENSOR_WRITE = 1


# ====================================================================
# Method A: Latest-only (our production approach)
# ====================================================================
def war_latest_only(opcodes, paths, offsets, sizes):
    """Returns set of event indices where WaR=1 using latest-READ-only."""
    n = len(opcodes)
    war_indices = set()
    last_read = {}  # path -> (offset, end, event_index)

    for i in range(n):
        op   = int(opcodes[i])
        path = paths[i]
        off  = int(offsets[i])
        end  = off + int(sizes[i])

        if op == SENSOR_WRITE:
            if path in last_read:
                r_off, r_end, r_idx = last_read[path]
                if min(end, r_end) > max(off, r_off):
                    war_indices.add(i)
        elif op == SENSOR_READ:
            last_read[path] = (off, end, i)

    return war_indices


# ====================================================================
# Method B: All-reads tracking (CLEAR-style full)
# ====================================================================
def war_all_reads(opcodes, paths, offsets, sizes):
    """Returns set of event indices where WaR=1 using ALL previous READs."""
    n = len(opcodes)
    war_indices = set()
    all_reads = defaultdict(list)  # path -> [(offset, end, event_index), ...]

    for i in range(n):
        op   = int(opcodes[i])
        path = paths[i]
        off  = int(offsets[i])
        end  = off + int(sizes[i])

        if op == SENSOR_WRITE:
            if path in all_reads:
                for r_off, r_end, r_idx in all_reads[path]:
                    if min(end, r_end) > max(off, r_off):
                        war_indices.add(i)
                        break  # at least one overlap is enough
        elif op == SENSOR_READ:
            all_reads[path].append((off, end, i))

    return war_indices


# ====================================================================
# Distance metric: for WaR=1 WRITEs, how far back is the matching READ?
# ====================================================================
def compute_war_distances(opcodes, paths, offsets, sizes):
    """For each WaR=1 WRITE, return the event distance to matching READ."""
    n = len(opcodes)
    distances = []
    last_read = {}  # path -> (offset, end, event_index)

    for i in range(n):
        op   = int(opcodes[i])
        path = paths[i]
        off  = int(offsets[i])
        end  = off + int(sizes[i])

        if op == SENSOR_WRITE:
            if path in last_read:
                r_off, r_end, r_idx = last_read[path]
                if min(end, r_end) > max(off, r_off):
                    distances.append(i - r_idx)
        elif op == SENSOR_READ:
            last_read[path] = (off, end, i)

    return distances


# ====================================================================
# File discovery
# ====================================================================
def find_files(family_filter=None):
    files = []
    # Benign
    for pattern in ['Benign_Only/*.parquet', 'Benign_Only/**/*.parquet']:
        for f in sorted(glob.glob(os.path.join(DATASET_DIR, pattern), recursive=True)):
            if not any(s in os.path.basename(f) for s in SKIP_FILES):
                files.append(('Benign', f))
    # Malware
    for fam in ALL_FAMILIES:
        if family_filter and fam.lower() != family_filter.lower():
            continue
        for f in sorted(glob.glob(os.path.join(DATASET_DIR, fam, '**', '*.parquet'),
                                  recursive=True)):
            if not any(s in os.path.basename(f) for s in SKIP_FILES):
                files.append((fam, f))
    if family_filter and family_filter.lower() == 'benign':
        files = [(f, p) for f, p in files if f == 'Benign']
    return files


# ====================================================================
# Main
# ====================================================================
def main():
    parser = argparse.ArgumentParser(
        description='Validate latest-only vs all-reads WaR coverage')
    parser.add_argument('--sample', type=int, default=0,
                        help='Sample N files per family (0=all)')
    parser.add_argument('--family', type=str, default=None,
                        help='Only check one family')
    args = parser.parse_args()

    files = find_files(args.family)
    print(f'[INFO] Dataset: {DATASET_DIR}')
    print(f'[INFO] Output:  {OUTPUT_DIR}')
    print(f'[INFO] Files:   {len(files)}')

    if args.sample > 0:
        # Sample per family
        from collections import Counter
        family_files = defaultdict(list)
        for fam, fp in files:
            family_files[fam].append((fam, fp))
        sampled = []
        rng = np.random.default_rng(42)
        for fam, flist in family_files.items():
            n = min(args.sample, len(flist))
            idx = rng.choice(len(flist), n, replace=False)
            sampled.extend([flist[i] for i in sorted(idx)])
        files = sampled
        print(f'[INFO] Sampled: {len(files)} files')

    t0 = time.time()

    # Per-family accumulators
    family_results = defaultdict(lambda: {
        'latest_count': 0, 'allreads_count': 0,
        'captured': 0, 'missed': 0,
        'distances': [], 'total_events': 0, 'files': 0
    })

    for fam, fp in files:
        try:
            df = pd.read_parquet(fp)
            df = df.sort_values(['Process ID', 'Timestamp']).reset_index(drop=True)

            opcodes = df['OpCode'].values
            paths   = df['Path Name'].fillna('').values
            offsets = df['Offset (Bytes)'].fillna(0).values
            sizes   = df['Size (Bytes)'].fillna(0).values
            pids    = df['Process ID'].values

            # Process per-PID
            for pid in df['Process ID'].unique():
                mask = pids == pid
                p_ops = opcodes[mask]
                p_paths = paths[mask]
                p_offs = offsets[mask]
                p_sizes = sizes[mask]

                # Method A: latest-only
                latest = war_latest_only(p_ops, p_paths, p_offs, p_sizes)
                # Method B: all-reads
                allreads = war_all_reads(p_ops, p_paths, p_offs, p_sizes)

                # Coverage
                captured = len(latest & allreads)
                missed = len(allreads - latest)

                fr = family_results[fam]
                fr['latest_count'] += len(latest)
                fr['allreads_count'] += len(allreads)
                fr['captured'] += captured
                fr['missed'] += missed
                fr['total_events'] += len(p_ops)

                # Distance metric (from latest-only matches)
                dists = compute_war_distances(p_ops, p_paths, p_offs, p_sizes)
                fr['distances'].extend(dists)

            family_results[fam]['files'] += 1
            del df

        except Exception as e:
            print(f'  [ERROR] {fp}: {e}')

    elapsed = time.time() - t0

    # ====================================================================
    # Results
    # ====================================================================
    print(f'\n{"=" * 70}')
    print(f'Validation complete in {elapsed:.0f}s')
    print(f'{"=" * 70}')

    summary = {}
    all_distances = []

    print(f'\n{"Family":<15} {"Events":>12} {"AllReads":>10} {"Latest":>10} '
          f'{"Captured":>10} {"Missed":>8} {"Rate":>8} {"DistP50":>8} {"DistP95":>8}')
    print('-' * 95)

    for fam in ['Benign'] + ALL_FAMILIES:
        fr = family_results.get(fam)
        if not fr or fr['files'] == 0:
            continue

        rate = fr['captured'] / max(fr['allreads_count'], 1) * 100
        dists = fr['distances']
        all_distances.extend(dists)

        d_p50 = int(np.percentile(dists, 50)) if dists else 0
        d_p95 = int(np.percentile(dists, 95)) if dists else 0
        d_max = int(max(dists)) if dists else 0

        print(f'{fam:<15} {fr["total_events"]:>12,} {fr["allreads_count"]:>10,} '
              f'{fr["latest_count"]:>10,} {fr["captured"]:>10,} {fr["missed"]:>8,} '
              f'{rate:>7.2f}% {d_p50:>8} {d_p95:>8}')

        summary[fam] = {
            'total_events': fr['total_events'],
            'files': fr['files'],
            'allreads_war': fr['allreads_count'],
            'latest_war': fr['latest_count'],
            'captured': fr['captured'],
            'missed': fr['missed'],
            'capture_rate_pct': round(rate, 4),
            'distance_p50': d_p50,
            'distance_p95': d_p95,
            'distance_max': d_max,
            'distance_mean': round(float(np.mean(dists)), 2) if dists else 0,
        }

    # Overall
    total_allreads = sum(fr['allreads_count'] for fr in family_results.values())
    total_captured = sum(fr['captured'] for fr in family_results.values())
    total_missed   = sum(fr['missed'] for fr in family_results.values())
    overall_rate   = total_captured / max(total_allreads, 1) * 100

    print('-' * 95)
    print(f'{"OVERALL":<15} {"":>12} {total_allreads:>10,} '
          f'{"":>10} {total_captured:>10,} {total_missed:>8,} {overall_rate:>7.2f}%')

    summary['_overall'] = {
        'allreads_war': total_allreads,
        'captured': total_captured,
        'missed': total_missed,
        'capture_rate_pct': round(overall_rate, 4),
        'distance_p50': int(np.percentile(all_distances, 50)) if all_distances else 0,
        'distance_p95': int(np.percentile(all_distances, 95)) if all_distances else 0,
        'distance_p99': int(np.percentile(all_distances, 99)) if all_distances else 0,
        'distance_max': int(max(all_distances)) if all_distances else 0,
    }

    # Thesis-ready verdict
    print(f'\n{"=" * 70}')
    if overall_rate >= 99:
        print(f'VERDICT: Capture rate {overall_rate:.2f}% >= 99% -- EXCELLENT')
        print('Latest-only is near-identical to all-reads tracking.')
    elif overall_rate >= 95:
        print(f'VERDICT: Capture rate {overall_rate:.2f}% >= 95% -- GOOD')
        print('Latest-only captures the vast majority of byte-overlap WaR events.')
    elif overall_rate >= 90:
        print(f'VERDICT: Capture rate {overall_rate:.2f}% >= 90% -- ACCEPTABLE')
        print('Latest-only misses some WaR events. Document as limitation.')
    else:
        print(f'VERDICT: Capture rate {overall_rate:.2f}% < 90% -- NEEDS INVESTIGATION')
        print('Consider using all-reads tracking instead.')

    if all_distances:
        p50 = int(np.percentile(all_distances, 50))
        p95 = int(np.percentile(all_distances, 95))
        print(f'\nDistance: P50={p50} events, P95={p95} events')
        if p95 <= 5:
            print('READ->WRITE distance is very small -- ransomware does sequential I/O.')
        elif p95 <= 20:
            print('READ->WRITE distance is moderate -- some interleaving present.')

    # Save JSON
    json_path = os.path.join(OUTPUT_DIR, 'coverage_summary.json')
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'\nSaved: {json_path}')

    # ====================================================================
    # Plot 1: Distance histogram
    # ====================================================================
    if all_distances:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Linear scale (capped at 50)
        capped = [min(d, 50) for d in all_distances]
        ax1.hist(capped, bins=50, color='#1E88E5', alpha=0.8, edgecolor='white')
        ax1.set_xlabel('Event Distance (READ → WRITE)', fontsize=12)
        ax1.set_ylabel('Count', fontsize=12)
        ax1.set_title('WaR Event Distance Distribution\n(capped at 50)', fontsize=13)
        ax1.axvline(np.percentile(all_distances, 50), color='red', linestyle='--',
                     label=f'P50={int(np.percentile(all_distances, 50))}')
        ax1.axvline(np.percentile(all_distances, 95), color='orange', linestyle='--',
                     label=f'P95={int(np.percentile(all_distances, 95))}')
        ax1.legend()

        # Log scale (full range)
        ax2.hist(all_distances, bins=100, color='#43A047', alpha=0.8, edgecolor='white')
        ax2.set_xlabel('Event Distance (READ → WRITE)', fontsize=12)
        ax2.set_ylabel('Count (log scale)', fontsize=12)
        ax2.set_title('WaR Event Distance (full range, log scale)', fontsize=13)
        ax2.set_yscale('log')

        plt.tight_layout()
        dist_path = os.path.join(OUTPUT_DIR, 'distance_histogram.png')
        plt.savefig(dist_path, dpi=150)
        plt.close()
        print(f'Saved: {dist_path}')

    # ====================================================================
    # Plot 2: Capture rate per family
    # ====================================================================
    families_with_data = [f for f in ['Benign'] + ALL_FAMILIES
                          if f in summary and summary[f]['allreads_war'] > 0]
    if families_with_data:
        rates = [summary[f]['capture_rate_pct'] for f in families_with_data]

        fig, ax = plt.subplots(figsize=(12, 5))
        bars = ax.bar(families_with_data, rates, color='#1E88E5', alpha=0.8,
                      edgecolor='white')

        # Color bars below 95% in orange
        for bar, rate in zip(bars, rates):
            if rate < 95:
                bar.set_color('#FB8C00')
            elif rate < 99:
                bar.set_color('#43A047')

        ax.axhline(95, color='red', linestyle='--', alpha=0.7, label='95% threshold')
        ax.axhline(99, color='green', linestyle='--', alpha=0.7, label='99% threshold')
        ax.set_ylabel('Capture Rate (%)', fontsize=12)
        ax.set_title('Latest-Only vs All-Reads WaR Capture Rate\n'
                      f'(Overall: {overall_rate:.2f}%)', fontsize=13)
        ax.set_ylim(min(min(rates) - 2, 90), 101)
        ax.legend()
        plt.xticks(rotation=30, ha='right')
        plt.tight_layout()

        rate_path = os.path.join(OUTPUT_DIR, 'capture_rate_by_family.png')
        plt.savefig(rate_path, dpi=150)
        plt.close()
        print(f'Saved: {rate_path}')

    print(f'\nAll outputs in: {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
