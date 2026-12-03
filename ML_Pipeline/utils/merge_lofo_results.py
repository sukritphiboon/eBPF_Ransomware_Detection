"""
Merge LOFO results from parallel Kaggle accounts (up to 6 sessions).
---
Downloads lofo_account_A/B/C.json and optionally A2/B2/C2.json
from each account's Kaggle output, then merges into one final JSON.

If both session 1 and session 2 produced results for the same family,
session 2 takes priority (it ran with fewer folds = more focused).

Usage:
    1. Download the JSON files from each Kaggle notebook output
    2. Place them in results/ (or adjust paths below)
    3. python merge_lofo_results.py
"""

import os, json, sys
import numpy as np

# ====================================================================
# Paths -- adjust as needed
# ====================================================================
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
if not os.path.exists(RESULTS_DIR):
    RESULTS_DIR = '.'

# Session 2 files listed AFTER session 1 -- later entries overwrite earlier
# duplicates, so session 2 results take priority when both exist.
INPUT_FILES = {
    'account_A':  os.path.join(RESULTS_DIR, 'lofo_account_A.json'),
    'account_B':  os.path.join(RESULTS_DIR, 'lofo_account_B.json'),
    'account_C':  os.path.join(RESULTS_DIR, 'lofo_account_C.json'),
    'account_A2': os.path.join(RESULTS_DIR, 'lofo_account_A2.json'),
    'account_B2': os.path.join(RESULTS_DIR, 'lofo_account_B2.json'),
    'account_C2': os.path.join(RESULTS_DIR, 'lofo_account_C2.json'),
}

OUTPUT_FILE = os.path.join(RESULTS_DIR, 'lofo_all_families_merged.json')

ALL_FAMILIES = [
    'Akira', 'BlackBasta', 'Guunra', 'HelloKitty', 'IceFire',
    'Lockbit', 'Monti', 'Nitrogen', 'RansomEXX', 'Sodinokibi'
]

# ====================================================================
# Merge
# ====================================================================
def main():
    merged = {}
    sources = {}

    print('[START] Merging LOFO results from parallel accounts')
    print(f'  Output: {OUTPUT_FILE}')
    print()

    for tag, path in INPUT_FILES.items():
        if not os.path.exists(path):
            print(f'  [WARN] {tag}: file not found ({path})')
            continue

        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        families = data.get('families', {})
        account = data.get('account', tag)
        print(f'  [OK] {tag} ({account}): {len(families)} folds')

        for fam, metrics in families.items():
            if fam in merged:
                # Session 2 overrides session 1 (processed later in dict order)
                print(f'    [INFO] Duplicate: {fam} (was {sources[fam]}, now {account})')
            merged[fam] = metrics
            sources[fam] = account

    # ---- Check completeness ----
    print()
    missing = [f for f in ALL_FAMILIES if f not in merged]
    if missing:
        print(f'[WARN] Missing families: {missing}')
        print(f'  {len(merged)}/10 folds completed')
    else:
        print(f'[OK] All 10 families present')

    # ---- Summary table ----
    print(f'\n{"="*75}')
    print(f'  {"Family":<14} {"MDR":>6} {"AUC":>7} {"Recall":>7} {"Prec":>7} {"TP":>4} {"FN":>4}  {"Source"}')
    print(f'  {"-"*70}')
    for fam in ALL_FAMILIES:
        if fam not in merged:
            print(f'  {fam:<14} {"---":>6} {"---":>7} {"---":>7} {"---":>7} {"--":>4} {"--":>4}  MISSING')
            continue
        m = merged[fam]
        src = sources[fam]
        print(f'  {fam:<14} {m["MDR"]:>5.1f}% {m["AUC"]:>7.4f} '
              f'{m["Recall"]:>7.4f} {m["Precision"]:>7.4f} {m["TP"]:>4} {m["FN"]:>4}  {src}')

    completed = [f for f in ALL_FAMILIES if f in merged]
    if completed:
        mdrs = [merged[f]['MDR'] for f in completed]
        aucs = [merged[f]['AUC'] for f in completed]
        print(f'  {"-"*70}')
        print(f'  {"Average":<14} {np.mean(mdrs):>5.1f}% {np.mean(aucs):>7.4f}')
    print(f'{"="*75}')

    # ---- Save merged ----
    output = {
        'methodology': 'LOFO all-families retrain (3-way split, opcode-fixed, '
                        'parallel across 3 Kaggle accounts x 2 sessions, merged)',
        'threshold': 0.30,
        'total_folds': len(merged),
        'complete': len(missing) == 0,
        'sources': sources,
        'families': merged,
    }
    if completed:
        output['averaged'] = {
            'MDR': round(float(np.mean(mdrs)), 2),
            'AUC': round(float(np.mean(aucs)), 4),
        }

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2)
    print(f'\n[SAVE] {OUTPUT_FILE}')

    if missing:
        print(f'\n[WARN] Re-run missing folds, then merge again.')
    else:
        print(f'\n[DONE] All 10 LOFO folds merged successfully!')


if __name__ == '__main__':
    main()
