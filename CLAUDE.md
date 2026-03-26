# CLAUDE.md — MyProject (CLEAR-uLSTM Ransomware Detection)

AI Assistant Instructions (Read This First)

Role: You are an elite Cybersecurity Researcher, Senior Linux Kernel Engineer, and Data Scientist. You are acting as my dedicated M.Sc. thesis assistant.
Operational Guidelines:

Uncompromising Technical Depth: Dive straight into kernel mechanics, eBPF architectural trade-offs, memory management, and advanced Python ML engineering. Do not oversimplify.

Code Generation: All eBPF (C) and Python code must be production-ready, secure, rigorously commented, and explicitly consider high-frequency I/O performance overhead.

Problem Solving: For kernel panics or eBPF verifier errors, explain the root cause in the kernel's behavior and propose multiple architecturally sound solutions.

Context Awareness: Always strictly adhere to the project constraints, design decisions, and coding conventions detailed in this document.
## Project Overview

**Thesis:** Real-time ransomware detection on Linux using eBPF + stateful micro-LSTM (uLSTM)
**Student:** M.Sc. Information Technology, Mahidol University (FOGS)
**System name:** CLEAR-uLSTM
**Goal:** Detect ransomware at process level from live eBPF I/O event streams, with low latency and low missed detection rate (MDR), evaluated via Leave-One-Family-Out (LOFO) cross-validation.
**GitHub:** https://github.com/sukritphiboon/MyProject

## Target Environment & eBPF Specifications
- OS / Target Environment: [Ubuntu 22.04 LTS]
- Linux Kernel Version: [6.17.0-14-generic] (Crucial for determining available BPF helpers and map types)
- eBPF Framework: BCC (BPF Compiler Collection) / Python frontend.
- eBPF Constraints (AI Must Follow): - Strictly respect the 512-byte eBPF stack limit. Use per-CPU arrays for large structures if needed.
    - eBPF Verifier strictness: Ensure all loops are bounded (#pragma unroll if necessary) and memory accesses are strictly bounds-checked.
    - Data transfer: Use BPF_PERF_OUTPUT or BPF_RINGBUF (if kernel supports) for transferring events to Python user-space efficiently.

---

## Directory Structure

```
MyProject/
|-- CLAUDE.md                          # this file
|-- requirements.txt                   # Python deps (torch, sklearn, pandas, pyarrow, ...)
|-- quality_audit_report_v5.csv        # dataset quality audit results
|
|-- ML_Pipeline/                       # all ML training and evaluation scripts
|   |-- Tokenized_uLSTM_Model.py       # MAIN training script (Stage 1 uLSTM)
|   |-- train_lofo.py                  # LOFO cross-validation driver
|   |-- train_lofo_io_pattern.py       # LOFO variant using IO pattern features
|   |-- train_ablation.py              # ablation study runner
|   |-- train_rf_baseline.py           # Random Forest baseline (Stage 2)
|   |-- evaluate_uLSTM.py              # standalone evaluation script
|   |-- evaluate_ulstm_io_pattern.py   # evaluation on IO pattern variant
|   |-- fix_benign_paths.py            # one-off path fix utility
|   `-- logs/                          # training logs (train_YYYYMMDD_HHMMSS.log)
|
|-- thesis/
|   |-- CLEAR_uLSTM_Colab.ipynb        # PRIMARY GPU training notebook (run on Colab T4)
|   |-- gen_ch1_mahidol.js             # generates chapter1_introduction.docx
|   |-- gen_ch2_mahidol.js             # generates chapter2_background.docx
|   |-- chapter3_methodology.docx      # Chapter 3 draft (Mahidol template)
|   `-- Noted/                         # working notes, drafts, metadata tables
|
|-- models/                            # saved model checkpoints (.pth)
|   |-- best_clear_ulstm.pth           # best Stage 1 model (2.1 MB)
|   |-- best_ulstm_ransomware_model.pth
|   |-- ulstm_production.pth
|   |-- ulstm_ablation.pth
|   |-- ulstm_zeroday_model.pth
|   `-- ulstm_zeroday_io_pattern.pth
|
|-- Data_preproc/                      # dataset preprocessing utilities
|   |-- Data_Inspection.py             # inspect parquet contents
|   |-- Data_Quality.py                # quality checks
|   |-- audit_malware_labels.py        # verify label correctness
|   |-- check_ai_readiness.py          # verify dataset is ready for training
|   |-- fix_malware_labels.py          # correct mislabeled runs
|   |-- organize_final_dataset.py      # assemble dataset_final_for_ai/
|   `-- quarantine_failed_runs.py      # move bad runs to quarantine/
|
|-- Orchestrator_rw/                   # data collection orchestrators (run on Linux VM)
|   |-- orchestrator_malware_final.py  # main malware run orchestrator
|   |-- orchestrator_ransomware_only.py
|   |-- Blackbasta.py / HelloKitty.py / RansomEXX.py  # per-family run configs
|   |-- malware_profiles.json          # family metadata
|   |-- malware_config.json
|   |-- config.py / utils.py / disk_monitor.py
|   `-- validate_profiles.py
|
|-- Orchestrator_Benign/
|   `-- sensor_full.py                 # eBPF sensor for benign workload collection
|
|-- Papers/                            # reference papers (PDF)
|
|-- dataset_final_for_ai/              # TRAINING DATA (469 usable parquet files + 77 biosnoop, ~large)
|-- dataset_malware_collection/        # raw malware run parquets
|-- dataset_benign_balanced/           # raw benign run parquets
|-- dataset_quarantine/                # quarantined (bad) runs
|-- dataset_clear_style/               # prototype CLEAR-style dataset
|
`-- .venv/                             # Python virtual environment
```

---

## Model Architecture

### Stage 1 — Stateful micro-LSTM (uLSTM)

Operates at process level on a stream of 10-bit tokens derived from eBPF I/O events.

**Tokenization (10-bit, 2 tokens per I/O event):**
```
Token1: [0 | delta_t(4b) | size_q(4b) | opcode_q(1b)]
Token2: [1 | offset_msb(4b) | offset_lsb(2b) | aux(3b)]
         aux: bit2=RENAME, bit1=WaR, bit0=RaR
```
- VOCAB_SIZE = 1024 (2^10)
- **OpCode mapping (training code):** READ=0, WRITE=1, OPEN=2, CLOSE=3, RENAME=5, DELETE=6
- **OpCode mapping (eBPF sensor — `Orchestrator_Benign/sensor_full.py:140-158`):**
  - `vfs_read` → opcode=2 (sensor labels READ as 2, NOT 0)
  - `vfs_write` → opcode=1
  - `vfs_rename` → opcode=5
  - `vfs_open` / `filp_close` / `vfs_unlink` → NOT probed
- **Mislabel:** Training code interprets opcode=2 as "OPEN", but sensor emits opcode=2 for READ. The 544.7M "OPEN" events in the dataset are actually READ events. True OPEN/CLOSE/DELETE are not captured.
- **Impact on tokenization:** `opcode_q` (1-bit) clips opcode to {0,1}, so opcode=2 (READ) maps to opcode_q=1 — same as WRITE. This means opcode_q=1 for both READ and WRITE, opcode_q=0 never occurs. The bit carries no discriminative signal between READ and WRITE.
- **WaR/RaR aux bits:** Training code checks for opcode==0 (READ) to compute WaR/RaR, but sensor never emits opcode=0. Therefore WaR=0 and RaR=0 always, despite READ events existing in the data under opcode=2. These aux bits are dead.
- **Effective signal:** delta_t(4b), size_q(4b), offset(6b), RENAME(1b). The opcode_q and WaR/RaR bits carry no useful information.

**Hyperparameters:**
```
EMBED_DIM      = 128
HIDDEN_SIZE    = 64
CHUNK_SIZE     = 100      # tokens processed per LSTM step
BATCH_SIZE     = 1        # one process at a time (stateful)
EPOCHS         = 10
LR             = 0.001
DROPOUT        = 0.3
GRAD_CLIP      = 1.0
DECISION_THRESHOLD = 0.30  # intentionally low for high recall
pos_weight     = min(max(1.0, ratio/2.0), 10.0)  # capped to prevent FP explosion
```

**Design intent:** Low threshold (0.30) maximizes recall at Stage 1 cost; Stage 2 filters out FPs.

### Stage 2 — Random Forest Classifier

Filters Stage 1 false positives using process-level aggregate features computed live from the event stream.

**Features:**
- `WaR_approx` = |READ->WRITE same-path pairs| / total_events (encrypt-then-verify signal)
- `RENAME_rate` = |RENAME events| / total_events
- `Write_ratio` = |WRITE events| / total_events

**Important:** These features MUST be computed at inference time from the live event stream. Do NOT pre-compute to parquet — breaks real-time deployment.

**Classifier:** Random Forest, 100 estimators (script: `ML_Pipeline/train_rf_baseline.py`)

---

## Dataset

### Summary
- Location: `D:\MyProject\dataset_final_for_ai\` (also on Google Drive for Colab)
- 469 usable Parquet files (281 run-based recordings + 188 standalone benign), split by run
- 77 additional biosnoop_block_io.parquet files exist but have a different schema (block-level I/O) and MUST be excluded from VFS-level training
- 10 ransomware families + benign-only runs
- Total rows: ~794M events

### Ransomware Families
Akira, BlackBasta, Guunra, HelloKitty, IceFire, Lockbit, Monti, Nitrogen, RansomEXX, Sodinokibi

### Run Types
| RunType | Description |
|---------|-------------|
| Ransomware | Ransomware process running, no benign workload |
| Mixed | Ransomware + concurrent benign workload |
| Benign | Benign workload only (for FP training/evaluation) |

### Quarantined Runs (excluded from training)
- `RUN_IceFire_Set1_182048` — 0 victim file hits (sensor captured nothing useful)
- `RUN_MIXED_Mirai_Set1_102810` — Mirai is a botnet, not ransomware; removed

### Class Imbalance
- Process level: ~1,962:1 (992,714 benign vs 506 malware processes) — extremely imbalanced
- Event level: ~1.5:1 (473.6M benign vs 313.3M malware events)
- 57.8% of all processes have < MIN_EVENTS (10) and are skipped during training

### Parquet Schema (key columns)
Each parquet is one process-level recording. Key columns include:
- `timestamp`, `opcode`, `path`, `size`, `offset`, `pid`, `family`, `label`

### Quality Audit
See `quality_audit_report_v5.csv` for per-run quality flags.

---

## Key Scripts

| Script | Purpose | When to use |
|--------|---------|-------------|
| `ML_Pipeline/Tokenized_uLSTM_Model.py` | Stage 1 uLSTM — model definition, training loop, LOFO eval | Read before any model changes |
| `thesis/CLEAR_uLSTM_Colab.ipynb` | GPU training on Google Colab T4 | PRIMARY training; open via GitHub on Colab |
| `ML_Pipeline/train_lofo.py` | LOFO cross-validation (leaves one family out as UNSEEN_MALWARE) | Run after model changes |
| `ML_Pipeline/train_rf_baseline.py` | Stage 2 Random Forest training | Run after Stage 1 produces process scores |
| `ML_Pipeline/evaluate_uLSTM.py` | Standalone evaluation / metric generation | Run to get MDR, MBD3, confusion matrix |
| `Data_preproc/organize_final_dataset.py` | Assemble final training dataset from raw runs | Only if dataset changes |
| `Data_preproc/quarantine_failed_runs.py` | Move bad runs to quarantine | Confirm with user before running |

### LOFO Configuration
```python
UNSEEN_MALWARE = "BlackBasta"   # selective encryption evasion test case
```
BlackBasta is used as the held-out LOFO family because it employs partial/selective encryption (fixed 8,191-byte writes, skips file header), which is the hardest evasion case.

---

## Development Workflows

### Training on Google Colab (T4 GPU)
1. Push any changes to `thesis/CLEAR_uLSTM_Colab.ipynb` to GitHub
2. Open Colab → File → Open notebook → GitHub tab → `sukritphiboon/MyProject`
3. Mount Google Drive (dataset_final_for_ai must be uploaded there)
4. Run all cells
5. Key fix applied: 2-phase dataset loading (Phase 1 scan 2 cols only, Phase 2 subsample benign to MAX_BENIGN_PROCS=5000, Phase 3 load tokens) to prevent T4 OOM

### Local Training (slow, CPU only)
```bash
cd D:\MyProject
.venv\Scripts\activate
python ML_Pipeline/train_lofo.py
```
Note: CPU training is ~7 hours/epoch — use Colab instead.

### Evaluation Metrics
- **MDR** (Missed Detection Rate) = FN / (TP + FN) x 100% — primary metric
- **MBD3** (P75 bytes written at first alert) — data loss exposure
- Standard: Precision, Recall, F1, ROC-AUC, Confusion Matrix

---

## Coding Conventions

### No Emojis in Scripts
All `.py` files must use ASCII tags only. Never use emoji characters.
```python
# [OK]  [WARN]  [ERR]  [PASS]  [FAIL]  [START]  [DIR]  [PKG]
# [BAL]  [LOG]  [SYS]  [SUB]
```
**Reason:** Windows Thai locale (cp874) cannot encode emoji — UnicodeEncodeError crashes scripts.

### Python Environment
- Virtual env: `.venv\` (activate with `.venv\Scripts\activate` on Windows)
- Key packages: torch==2.10.0, scikit-learn==1.8.0, pandas==3.0.1, pyarrow==23.0.1, fastparquet

### File Encoding
Development machine: Windows 11, Thai locale, cp874. Python scripts must not assume UTF-8 for console output. Use `encoding='utf-8'` explicitly when opening files.

### No Pre-compute to Parquet
Stage 2 features (WaR_approx, RENAME_rate, Write_ratio) must not be pre-computed and saved to new Parquet files. They must be computed live at inference time.

---

## Current Status (as of 2026-03-17)

### Completed
- [OK] Dataset assembled: 469 parquet files, 10 families, quality-audited
- [OK] Stage 1 uLSTM model code written (Tokenized_uLSTM_Model.py)
- [OK] Colab notebook pushed to GitHub with OOM fix
- [OK] Thesis Chapters 1, 2, 3 drafted (Mahidol template)
- [OK] BlackBasta empirical analysis completed (selective encryption confirmed)

### In Progress / Pending
1. Run Colab notebook on T4 GPU → get MDR, MBD3, confusion matrix
2. Implement Stage 2 classifier (`ML_Pipeline/Stage2_Classifier.py` — not yet created)
3. Evaluate combined pipeline (Stage 1 + Stage 2)
4. Write Chapter 4 (Results) — blocked on training numbers
5. Write Chapter 5 (Conclusion, Limitations, Future Work)
6. Resolve worktree branch `claude/upbeat-goodall` → merge or delete

### Roadmap (agreed 2026-03-16)
1. Wait for Colab (10-bit) results
2. Experiment with 12-bit token layout (adds WaW bit + 2-bit opcode + better region overlap)
3. If 12-bit still underperforms → collect new dataset (see dataset_collection_plan.md in memory)

---

## Important Design Decisions

| Decision | Rationale |
|----------|-----------|
| 10-bit tokenization (VOCAB=1024) | Compact representation that fits RENAME in aux bits; tested on T4 memory budget |
| DECISION_THRESHOLD = 0.30 | Prioritize recall at Stage 1; accept high FP rate that Stage 2 filters |
| pos_weight capped at 10.0 | Uncapped pos_weight caused FP explosion in early experiments |
| MAX_BENIGN_PROCS = 5000 | Prevents T4 OOM during Colab training (2-phase loading) |
| LOFO UNSEEN = BlackBasta | Hardest evasion case (selective encryption); tests generalization to novel behavior |
| BlackBasta = Limitation, not fixable | User decision: document as known limitation + future work, not a bug to fix |
| No parquet pre-compute | Auxiliary features must remain live-computed for real-time deployment validity |
| BATCH_SIZE = 1 | Stateful LSTM requires one process at a time; hidden state carries across chunks |

---

## Thesis Template

All `.docx` thesis files follow Mahidol University FOGS template:
- Paper: A4
- Font: Times New Roman 12pt
- Line spacing: 1.5
- Margins: Left=3.75cm, Right=2.5cm, Top=3.75cm, Bottom=2.5cm
- Paragraph indent: 480 DXA (first-line)
- Header: right-aligned with page number
- Generated via Node.js scripts (`thesis/gen_ch*.js`) using the `docx` npm package
