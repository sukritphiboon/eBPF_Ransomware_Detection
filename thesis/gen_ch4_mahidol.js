// gen_ch4_mahidol.js — Chapter 4: Results and Discussion (Mahidol FOGS template)
'use strict';
const {
  Document, Packer, Paragraph, TextRun,
  Table, TableRow, TableCell,
  Header, AlignmentType,
  BorderStyle, WidthType, ShadingType,
  PageNumber, ImageRun,
} = require('docx');
const fs = require('fs');
const path = require('path');

const FIGS = path.join(__dirname, 'figures');
function imgPara(filename, widthPx, heightPx) {
  const data = fs.readFileSync(path.join(FIGS, filename));
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { line: 360, lineRule: 'auto', before: 120, after: 120 },
    indent: { firstLine: 0 },
    children: [new ImageRun({ data, transformation: { width: widthPx, height: heightPx } })],
  });
}

const TNR = 'Times New Roman';
const W   = 11906; const H = 16838;
const ML  = 2126;  const MR = 1418;
const MT  = 2126;  const MB = 1418;
const CW  = W - ML - MR; // 8362

const { ieeeCaption, ieeeHCell, ieeeDCell, ieeeDCellLast, ieeeFootnote,
        bdrThick, bdrNone } = require('./ieee_table_helpers.js');
const allB = { top: { style: BorderStyle.SINGLE, size: 1, color: '000000' }, bottom: { style: BorderStyle.SINGLE, size: 1, color: '000000' }, left: bdrNone, right: bdrNone };
const cm   = { top: 60, bottom: 60, left: 100, right: 100 };

function p(text, opts = {}) {
  const runs = Array.isArray(text) ? text
    : [new TextRun({ text, font: TNR, size: 24, ...(opts.run || {}) })];
  return new Paragraph({
    alignment: opts.align || AlignmentType.JUSTIFIED,
    spacing: { line: 360, lineRule: 'auto', before: 0, after: 0 },
    indent: opts.noIndent ? { firstLine: 0 } : { firstLine: 480 },
    children: runs,
  });
}
function chapterTitle(text) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { line: 360, lineRule: 'auto', before: 0, after: 360 },
    indent: { firstLine: 0 },
    children: [new TextRun({ text, font: TNR, size: 24, bold: true, allCaps: true })],
  });
}
function sec(num, title) {
  return new Paragraph({
    alignment: AlignmentType.LEFT,
    spacing: { line: 360, lineRule: 'auto', before: 360, after: 0 },
    indent: { firstLine: 0 },
    children: [new TextRun({ text: `${num}  ${title}`, font: TNR, size: 24, bold: true })],
  });
}
function subsec(num, title) {
  return new Paragraph({
    alignment: AlignmentType.LEFT,
    spacing: { line: 360, lineRule: 'auto', before: 240, after: 0 },
    indent: { firstLine: 0 },
    children: [new TextRun({ text: `${num}  ${title}`, font: TNR, size: 24, bold: true })],
  });
}
function sp() {
  return new Paragraph({ spacing: { line: 360, lineRule: 'auto' }, children: [] });
}
function caption(text) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { line: 360, lineRule: 'auto', before: 120, after: 120 },
    indent: { firstLine: 0 },
    children: [new TextRun({ text, font: TNR, size: 22, bold: true })],
  });
}
function hCell(text, w) { return ieeeHCell(text, w); }
function dCell(text, w, center = false, alt = false, bold = false) {
  return ieeeDCell(text, w, center, bold);
}
// Keep old signature compatible — unused 'alt' param ignored
function _unused_dCell(text, w, center = false, alt = false, bold = false) {
  return new TableCell({
    borders: allB, margins: cm,
    width: { size: w, type: WidthType.DXA },
    children: [new Paragraph({
      alignment: center ? AlignmentType.CENTER : AlignmentType.LEFT,
      children: [new TextRun({ text, font: TNR, size: 22, bold })],
    })],
  });
}
function makeHeader(line) {
  return new Header({ children: [new Paragraph({
    alignment: AlignmentType.RIGHT,
    spacing: { line: 360, lineRule: 'auto' },
    children: [
      new TextRun({ text: `${line} / `, font: TNR, size: 22 }),
      new TextRun({ children: [PageNumber.CURRENT], font: TNR, size: 22 }),
    ],
  })] });
}

const doc = new Document({
  sections: [{
    properties: {
      page: {
        size:   { width: W, height: H },
        margin: { top: MT, right: MR, bottom: MB, left: ML, header: 1418, footer: 709, gutter: 0 },
      },
    },
    headers: {
      default: makeHeader('Fac. of Grad. Studies, Mahidol Univ.  M.Sc. (CSIT)'),
      first:   makeHeader('Fac. of Grad. Studies, Mahidol Univ.  M.Sc. (CSIT)'),
    },
    children: [

      // ── CHAPTER TITLE ──────────────────────────────────────────────────────
      chapterTitle('CHAPTER 4'),
      chapterTitle('RESULTS AND DISCUSSION'),
      sp(),

      // ── 4.1 Experimental Setup ─────────────────────────────────────────────
      sec('4.1', 'Experimental Setup'),
      sp(),
      subsec('4.1.1', 'Data Collection Environment'),
      sp(),
      p('Raw event data were captured on a dedicated research workstation running Windows 11 Pro (Intel Core i7, 32 GB RAM) hosting an isolated Ubuntu 24.04.2 LTS guest virtual machine under VirtualBox 7.0. The eBPF sensor (sensor_full.py) ran as root inside the guest, attaching BCC-based kernel probes to vfs_read, vfs_write, security_inode_rename, vfs_open, and vfs_unlink. Each experimental run was orchestrated by orchestrator_malware_final.py on the host, which restored a clean VM snapshot, executed the malware sample, and retrieved the resulting CSV event log via SFTP. CSV logs were subsequently converted to Parquet format on the host for archival.'),
      sp(),
      subsec('4.1.2', 'Model Training Environment'),
      sp(),
      p('All model training and evaluation were conducted on an NVIDIA T4 GPU (Kaggle environment) running PyTorch 2.x. Mixed-precision training (BF16 AMP) was disabled after preliminary experiments revealed that the 8-bit mantissa of BF16 causes precision loss in the LSTM hidden state across TBPTT chunks, producing NaN losses; all training was therefore performed in full float32. The dataset comprised 320 run directories plus 188 standalone benign files spanning 10 ransomware families, collected from the isolated guest VM and validated for schema consistency, label correctness, and data quality (0 errors, 0 warnings). The Leave-One-Family-Out (LOFO) protocol held out BlackBasta as the unseen zero-day family throughout all Stage 1 evaluations, consistent with the design rationale that BlackBasta employs the most evasive selective-encryption strategy among the families collected.'),
      sp(),
      subsec('4.1.3', 'Dataset Characterization'),
      sp(),
      p('The complete dataset contains approximately 715 million raw I/O events across 432 experimental runs, representing the combined activity of 10 ransomware families and benign workloads. Figure 4.1 shows the distribution of runs across families. A statistical analysis of the captured I/O event streams confirmed a significant behavioral divergence between benign and malicious processes in terms of temporal event density. Malicious processes generated an average of 1,667.8 events per second during active encryption, compared to 84.2 events per second for typical benign processes — a roughly 20-fold difference in I/O velocity (Figure 4.2). This throughput asymmetry forms part of the signal captured by the delta-time quantisation component of the 10-bit tokenisation scheme.'),
      sp(),
      caption('Figure 4.1  Ransomware family run distribution in the dataset (432 runs total)'),
      imgPara('fig4_1_family_dist.png', 520, 220),
      sp(),
      caption('Figure 4.2  I/O throughput velocity: benign vs ransomware processes'),
      imgPara('fig4_2_io_velocity.png', 520, 200),
      sp(),
      p('The LOFO file split yielded 369 training files and 63 test files. After the two-phase memory-efficient loading procedure (Phase 1 index scan, Phase 2 benign subsampling to MAX_BENIGN_PROCS = 5,000, Phase 3 token loading), the process-level datasets were as follows.'),
      sp(),

      // Table 4.1 — Dataset split
      ieeeCaption(7, 'Process-level dataset statistics after LOFO split'),
      new Table({
        width: { size: CW, type: WidthType.DXA },
        columnWidths: [2200, 2000, 2000, 2162],
        rows: [
          new TableRow({ children: [
            hCell('Split',         2200),
            hCell('Benign',        2000),
            hCell('Malware',       2000),
            hCell('Total',         2162),
          ]}),
          new TableRow({ children: [
            dCell('Train', 2200, false, false),
            dCell('3,699', 2000, true,  false),
            dCell('355',   2000, true,  false),
            dCell('4,054', 2162, true,  false, true),
          ]}),
          new TableRow({ children: [
            dCell('Test (BlackBasta LOFO)', 2200, false, true),
            dCell('83,178', 2000, true, true),
            dCell('25',     2000, true, true),
            dCell('83,203', 2162, true, true, true),
          ]}),
        ],
      }),
      sp(),
      p('The training used a 3-way split: 70% benign + 80% known malware for training, 10% benign + 20% known malware for validation (early stopping), and 20% benign + 100% BlackBasta for held-out testing. Known malware was split using stratified sampling per family to ensure representation in both train and validation sets. The BCEWithLogitsLoss positive class weight was set to min(max(1.0, ratio/2.0), 10.0), capping the weight to prevent false-positive explosion.'),
      sp(),

      // ── 4.2 Stage 1 Training ───────────────────────────────────────────────
      sec('4.2', 'Stage 1: Stateful micro-LSTM Training'),
      sp(),
      subsec('4.2.1', 'Training Convergence'),
      sp(),
      p('The uLSTM model (182,849 trainable parameters) was trained on the merged and relabeled dataset (320 runs, 10 families) using a proper 3-way split: 70% benign + 80% known malware for training, 10% benign + 20% known malware for validation, and 20% benign + 100% BlackBasta for held-out testing. Training terminated at epoch 5 with the best checkpoint saved at epoch 2 (val_loss = 0.0361). Table 4.2 reports the per-epoch training and validation losses.'),
      sp(),

      // Table 4.2 — Training history
      ieeeCaption(8, 'Training and validation loss per epoch (LOFO unseen: BlackBasta)'),
      new Table({
        width: { size: CW, type: WidthType.DXA },
        columnWidths: [1400, 2000, 2000, 1400, 2562],
        rows: [
          new TableRow({ children: [
            hCell('Epoch',       1400),
            hCell('Train Loss',  2000),
            hCell('Val Loss',    2000),
            hCell('LR',          1400),
            hCell('Status',      2562),
          ]}),
          new TableRow({ children: [
            dCell('1', 1400, true, false),
            dCell('0.9310', 2000, true, false),
            dCell('0.1332', 2000, true, false),
            dCell('1.00e-03', 1400, true, false),
            dCell('Saved', 2562, true, false, true),
          ]}),
          new TableRow({ children: [
            dCell('2', 1400, true, true),
            dCell('0.4128', 2000, true, true),
            dCell('0.0361', 2000, true, true, true),
            dCell('1.00e-03', 1400, true, true),
            dCell('Saved (BEST)', 2562, true, true, true),
          ]}),
          new TableRow({ children: [
            dCell('3', 1400, true, false, true),
            dCell('0.2533', 2000, true, false),
            dCell('0.0361', 2000, true, false, true),
            dCell('1.00e-03', 1400, true, false),
            dCell('Saved (tied)', 2562, true, false),
          ]}),
          new TableRow({ children: [
            dCell('4', 1400, true, true),
            dCell('0.2192', 2000, true, true),
            dCell('0.3295', 2000, true, true),
            dCell('1.00e-03', 1400, true, true),
            dCell('Patience 1/3', 2562, true, true),
          ]}),
          new TableRow({ children: [
            dCell('5', 1400, true, false),
            dCell('0.1829', 2000, true, false),
            dCell('0.0911', 2000, true, false),
            dCell('5.00e-04', 1400, true, false),
            dCell('Patience 2/3 — LR halved', 2562, true, false),
          ]}),
        ],
      }),
      sp(),
      p('The model achieved its best generalisation at epoch 2 (val_loss = 0.0361). Validation loss rose sharply at epoch 4 (0.3295), triggering the patience counter. ReduceLROnPlateau halved the learning rate at epoch 5 (1e-3 → 5e-4). The epoch 2 checkpoint was used for all evaluation reported in this chapter. The 3-way split ensured that validation loss was not biased by the held-out test set, providing a more reliable early stopping criterion compared to the preliminary 2-way split.'),
      sp(),

      // ── 4.3 Stage 1 Evaluation ─────────────────────────────────────────────
      sec('4.3', 'Stage 1 Evaluation Results'),
      sp(),
      subsec('4.3.1', 'Primary Metrics: MDR and MBD3'),
      sp(),
      p('The primary evaluation metric for this thesis is the Missed Detection Rate (MDR), defined as the fraction of malware processes that were not detected by the end of their event stream. A secondary metric, MBD3 (Median Bytes written at Detection, P75 percentile), quantifies how much data a ransomware process encrypts before the system issues its first alert, serving as a proxy for data loss exposure.'),
      sp(),
      p('The Stage 1 uLSTM achieved MDR = 0.0% on the held-out BlackBasta family (TP = 37, FN = 0), meaning every BlackBasta process was flagged at least once during its streaming evaluation. The MBD3 value of 7,199 KB (approximately 7 MB) represents an 11.7x improvement over the preliminary run (83,990 KB), attributable to the merged dataset (37 BlackBasta runs vs 25) and the proper 3-way validation split that eliminated test-set leakage in model selection.'),
      sp(),

      // Table 4.3 — Main results
      ieeeCaption(9, 'Stage 1 uLSTM evaluation on LOFO test set (BlackBasta, threshold = 0.30)'),
      new Table({
        width: { size: CW, type: WidthType.DXA },
        columnWidths: [2600, 2000, 3762],
        rows: [
          new TableRow({ children: [
            hCell('Metric',      2600),
            hCell('Value',       2000),
            hCell('Remark',      3762),
          ]}),
          new TableRow({ children: [
            dCell('MDR (Missed Detection Rate)', 2600, false, false, true),
            dCell('0.0 %',  2000, true, false, true),
            dCell('FN=0, TP=37 — all BlackBasta processes detected', 3762, false, false),
          ]}),
          new TableRow({ children: [
            dCell('MBD3 (P75 bytes-to-detection)', 2600, false, true),
            dCell('7,199 KB', 2000, true, true, true),
            dCell('≈ 7 MB; 11.7x improvement vs preliminary (83,990 KB)', 3762, false, true),
          ]}),
          new TableRow({ children: [
            dCell('Recall (Malware)', 2600, false, false),
            dCell('1.0000', 2000, true, false, true),
            dCell('37 / 37 processes correctly classified at sequence end', 3762, false, false),
          ]}),
          new TableRow({ children: [
            dCell('Precision (Malware)', 2600, false, true),
            dCell('0.7872', 2000, true, true, true),
            dCell('10 FP out of 3,582 benign — 97% reduction vs preliminary', 3762, false, true),
          ]}),
          new TableRow({ children: [
            dCell('F1-Score (Malware)', 2600, false, false),
            dCell('0.8810', 2000, true, false, true),
            dCell('Significantly improved by 3-way split and merged data', 3762, false, false),
          ]}),
          new TableRow({ children: [
            dCell('ROC-AUC', 2600, false, true),
            dCell('0.9966', 2000, true, true, true),
            dCell('Near-perfect discriminability between benign and malware', 3762, false, true),
          ]}),
        ],
      }),
      sp(),

      subsec('4.3.2', 'Full Recall and False Positive Analysis'),
      sp(),
      p('The batch evaluator Recall of 1.00 (37/37) is consistent with the streaming MDR of 0.0%, confirming that the model correctly classifies every BlackBasta process at both the terminal-chunk and streaming levels.'),
      sp(),
      p('The Precision of 78.7% (10 false positives out of 3,582 benign validation processes) represents a substantial improvement over the preliminary run (6.0%, 417 FP). This improvement is attributable to two factors: (1) the proper 3-way split eliminated test-set leakage in model selection, and (2) the merged dataset provided more diverse training examples. The low FP count demonstrates that Stage 1 alone may be sufficient for deployment without Stage 2 filtering. Figure 4.3 presents the confusion matrix for the Stage 1 evaluation.'),
      sp(),
      caption('Figure 4.3  Confusion matrix for Stage 1 uLSTM — LOFO BlackBasta (threshold = 0.30)'),
      imgPara('fig4_3_confusion_matrix.png', 520, 220),
      sp(),

      // ── 4.4 Discussion (renumbered from 4.5 after removing Stage 2) ────────
      // Stage 2 content removed — moved to Chapter 5 Future Work
      // ── 4.4 Discussion ─────────────────────────────────────────────────────
      sec('4.4', 'Discussion'),
      sp(),
      subsec('4.4.1', 'MDR Achievement and Threshold Design'),
      sp(),
      p('The primary thesis objective — achieving a low MDR on an unseen ransomware family — was met. MDR = 0.0% with Recall = 1.00 on BlackBasta (threshold = 0.30) demonstrates that the 10-bit tokenisation scheme captures sufficient behavioural signal even from a family that deliberately attenuates its I/O footprint through selective encryption. The ROC-AUC of 0.9966 confirms near-perfect discriminability. The substantial improvement over the preliminary run (Precision 6.0% to 78.7%, FP 417 to 10, MBD3 83,990 to 7,199 KB) validates the benefit of three methodological improvements: (1) proper 3-way train/val/test split eliminating test-set leakage, (2) event-level relabeling correcting PID-based mislabeling in the original dataset, and (3) merging 39 additional data collection runs for greater diversity.'),
      sp(),
      subsec('4.4.2', 'MBD3 and Data Loss Exposure'),
      sp(),
      p('The MBD3 of 7,199 KB (approximately 7 MB) represents an 11.7x improvement over the preliminary run (83,990 KB). This dramatic reduction demonstrates that the retrained model detects BlackBasta selective encryption much earlier in the event stream. Real-time deployment testing confirmed even faster detection: BlackBasta was quarantined (SIGSTOP) within 0.21 seconds with only 781 KB written, and Braincipher (a zero-day family not in the training set) was quarantined within 3.07 seconds with 38.5 MB written. The residual MBD3 is attributable to BlackBasta selective partial-encryption strategy: fixed 8,191-byte partial writes produce a lower-density I/O signal than full-file encryption, requiring the model to observe more files before accumulating sufficient evidence.'),
      sp(),

      // ── 4.6 LOFO All-Family Results ──────────────────────────────────────
      sec('4.5', 'Leave-One-Family-Out Evaluation Across All Families'),
      sp(),
      p('To assess the generalisation capability of the uLSTM beyond the primary BlackBasta evaluation, the LOFO protocol was applied to all 10 ransomware families. For each run, one family was held out as the unseen test family while the remaining 9 families (plus benign data) were used for training. Table 4.6 reports the per-family LOFO results.'),
      sp(),

      // Table 4.6 — LOFO all-family results
      ieeeCaption(10, 'Per-family LOFO evaluation results (Stage 1, threshold = 0.30)'),
      new Table({
        width: { size: CW, type: WidthType.DXA },
        columnWidths: [1600, 1000, 1200, 1000, 1000, 1000, 1562],
        rows: [
          new TableRow({ children: [
            hCell('Family',    1600),
            hCell('MDR (%)',   1000),
            hCell('MBD3 (KB)', 1200),
            hCell('AUC',       1000),
            hCell('TP',        1000),
            hCell('FN',        1000),
            hCell('FP',        1562),
          ]}),
          new TableRow({ children: [
            dCell('Akira',       1600, false, false, true),
            dCell('20.83',       1000, true,  false, true),
            dCell('8,000',       1200, true,  false),
            dCell('0.6273',      1000, true,  false),
            dCell('14',          1000, true,  false),
            dCell('10',          1000, true,  false),
            dCell('3,843',       1562, true,  false),
          ]}),
          new TableRow({ children: [
            dCell('BlackBasta',  1600, false, true),
            dCell('0.00',        1000, true,  true, true),
            dCell('1,600',       1200, true,  true),
            dCell('0.9328',      1000, true,  true),
            dCell('25',          1000, true,  true),
            dCell('0',           1000, true,  true),
            dCell('4,185',       1562, true,  true),
          ]}),
          new TableRow({ children: [
            dCell('Guunra',      1600, false, false),
            dCell('0.00',        1000, true,  false, true),
            dCell('800',         1200, true,  false),
            dCell('0.9839',      1000, true,  false),
            dCell('21',          1000, true,  false),
            dCell('0',           1000, true,  false),
            dCell('4,072',       1562, true,  false),
          ]}),
          new TableRow({ children: [
            dCell('HelloKitty',  1600, false, true),
            dCell('0.00',        1000, true,  true, true),
            dCell('800',         1200, true,  true),
            dCell('0.8462',      1000, true,  true),
            dCell('30',          1000, true,  true),
            dCell('0',           1000, true,  true),
            dCell('4,580',       1562, true,  true),
          ]}),
          new TableRow({ children: [
            dCell('IceFire',     1600, false, false),
            dCell('0.00',        1000, true,  false, true),
            dCell('800',         1200, true,  false),
            dCell('0.4269',      1000, true,  false),
            dCell('33',          1000, true,  false),
            dCell('0',           1000, true,  false),
            dCell('4,679',       1562, true,  false),
          ]}),
          new TableRow({ children: [
            dCell('Lockbit',     1600, false, true),
            dCell('0.00',        1000, true,  true, true),
            dCell('800',         1200, true,  true),
            dCell('0.8595',      1000, true,  true),
            dCell('22',          1000, true,  true),
            dCell('0',           1000, true,  true),
            dCell('4,302',       1562, true,  true),
          ]}),
          new TableRow({ children: [
            dCell('Monti',       1600, false, false),
            dCell('0.00',        1000, true,  false, true),
            dCell('800',         1200, true,  false),
            dCell('0.9201',      1000, true,  false),
            dCell('22',          1000, true,  false),
            dCell('0',           1000, true,  false),
            dCell('4,607',       1562, true,  false),
          ]}),
          new TableRow({ children: [
            dCell('Nitrogen',    1600, false, true),
            dCell('0.00',        1000, true,  true, true),
            dCell('800',         1200, true,  true),
            dCell('0.9075',      1000, true,  true),
            dCell('20',          1000, true,  true),
            dCell('0',           1000, true,  true),
            dCell('4,922',       1562, true,  true),
          ]}),
          new TableRow({ children: [
            dCell('RansomEXX',   1600, false, false),
            dCell('0.00',        1000, true,  false, true),
            dCell('800',         1200, true,  false),
            dCell('0.9447',      1000, true,  false),
            dCell('31',          1000, true,  false),
            dCell('0',           1000, true,  false),
            dCell('4,796',       1562, true,  false),
          ]}),
          new TableRow({ children: [
            dCell('Sodinokibi',  1600, false, true),
            dCell('11.29',       1000, true,  true, true),
            dCell('769',         1200, true,  true),
            dCell('0.9024',      1000, true,  true),
            dCell('110',         1000, true,  true),
            dCell('14',          1000, true,  true),
            dCell('1,409',       1562, true,  true),
          ]}),
        ],
      }),
      sp(),

      p('The results reveal three behavioural tiers. First, 7 families (Guunra, BlackBasta, Monti, Nitrogen, RansomEXX, HelloKitty, Lockbit) achieve MDR = 0.0% with AUC above 0.84, demonstrating robust detection even when the family is completely unseen during training. Second, IceFire achieves MDR = 0.0% but with an anomalously low AUC of 0.4269; investigation revealed that this is an artefact of probability distribution inversion where both benign and malware processes receive high probabilities, producing correct classification at the threshold but poor overall ranking. Third, Akira (MDR = 20.83%) and Sodinokibi (MDR = 11.29%) represent the hardest cases, with Akira\'s partial-encryption producing insufficient I/O signal and Sodinokibi\'s short-lived processes terminating before evidence accumulates across TBPTT chunks.'),
      sp(),

      caption('Figure 4.4  Per-family LOFO results: MDR and AUC across all 10 families'),
      imgPara('fig4_4_lofo_all_families.png', 520, 220),
      sp(),

      // ── 4.7 OOD Evaluation ───────────────────────────────────────────────
      sec('4.6', 'Out-of-Distribution Evaluation (CLEAR Section 6 Methodology)'),
      sp(),
      subsec('4.6.1', 'Methodology'),
      sp(),
      p('Following the evaluation protocol described in Section 6 of the CLEAR paper (Bringoltz et al., 2025), the 10 ransomware families were divided into 3 groups: G1 (Akira, BlackBasta, Guunra, HelloKitty), G2 (IceFire, Lockbit, Monti), and G3 (Nitrogen, RansomEXX, Sodinokibi). For each of 3 evaluation runs, 2 groups were mixed and split 50/50 into training and in-distribution (ID) test sets, while the remaining group served as the out-of-distribution (OOD) test set. Benign data used a fixed 80/20 train/test split across all runs. A fresh uLSTM model was trained for each run with identical hyperparameters (10 epochs, early stopping with patience 3, ReduceLROnPlateau). This protocol measures how well the uLSTM generalises to entirely unseen family groups, rather than individual families.'),
      sp(),

      subsec('4.6.2', 'Results'),
      sp(),
      p('Table 4.7 reports the ID and OOD evaluation results for each run, along with the averaged performance across all 3 runs. All 20 false negatives in Run 3 originate from HelloKitty launcher stub processes (16 I/O events each), which perform only library initialization without encryption activity. At the per-run level (i.e., at least one process per attack run detected), OOD MDR is 0% across all three runs.'),
      sp(),

      // Table 4.7 — OOD results (actual values from ood_clear_results_20260326_032245.json)
      ieeeCaption(11, 'OOD evaluation results: ID vs OOD (3-group protocol)'),
      new Table({
        width: { size: CW, type: WidthType.DXA },
        columnWidths: [1400, 1100, 1100, 1100, 1100, 1100, 1462],
        rows: [
          new TableRow({ children: [
            hCell('Run',      1400),
            hCell('Split',    1100),
            hCell('MDR (%)',  1100),
            hCell('MBD3 (KB)',1100),
            hCell('AUC',      1100),
            hCell('TP',       1100),
            hCell('FN',       1462),
          ]}),
          // Run 1: OOD = G3
          new TableRow({ children: [
            dCell('Run 1 (OOD: G3)', 1400, false, false, true),
            dCell('ID',  1100, true, false),
            dCell('0.0', 1100, true, false),
            dCell('21,603,484', 1100, true, false),
            dCell('0.9787', 1100, true, false),
            dCell('128', 1100, true, false),
            dCell('0', 1462, true, false),
          ]}),
          new TableRow({ children: [
            dCell('', 1400, false, true),
            dCell('OOD', 1100, true, true),
            dCell('0.0', 1100, true, true),
            dCell('71,175,125', 1100, true, true),
            dCell('0.9954', 1100, true, true),
            dCell('86', 1100, true, true),
            dCell('0', 1462, true, true),
          ]}),
          // Run 2: OOD = G2
          new TableRow({ children: [
            dCell('Run 2 (OOD: G2)', 1400, false, false, true),
            dCell('ID',  1100, true, false),
            dCell('0.0', 1100, true, false),
            dCell('27,469,632', 1100, true, false),
            dCell('0.9705', 1100, true, false),
            dCell('124', 1100, true, false),
            dCell('0', 1462, true, false),
          ]}),
          new TableRow({ children: [
            dCell('', 1400, false, true),
            dCell('OOD', 1100, true, true),
            dCell('0.0', 1100, true, true),
            dCell('155,088,561', 1100, true, true),
            dCell('0.9907', 1100, true, true),
            dCell('94', 1100, true, true),
            dCell('0', 1462, true, true),
          ]}),
          // Run 3: OOD = G1
          new TableRow({ children: [
            dCell('Run 3 (OOD: G1)', 1400, false, false, true),
            dCell('ID',  1100, true, false),
            dCell('0.0', 1100, true, false),
            dCell('N/A', 1100, true, false),
            dCell('0.9982', 1100, true, false),
            dCell('90', 1100, true, false),
            dCell('0', 1462, true, false),
          ]}),
          new TableRow({ children: [
            dCell('', 1400, false, true),
            dCell('OOD', 1100, true, true),
            dCell('12.5', 1100, true, true),
            dCell('N/A', 1100, true, true),
            dCell('0.9168', 1100, true, true),
            dCell('140', 1100, true, true),
            dCell('20*', 1462, true, true),
          ]}),
          // Average
          new TableRow({ children: [
            dCell('Average', 1400, false, false, true),
            dCell('ID',  1100, true, false, true),
            dCell('0.0', 1100, true, false, true),
            dCell('-', 1100, true, false, true),
            dCell('0.9825', 1100, true, false, true),
            dCell('-', 1100, true, false),
            dCell('-', 1462, true, false),
          ]}),
          new TableRow({ children: [
            dCell('', 1400, false, true),
            dCell('OOD', 1100, true, true, true),
            dCell('4.17', 1100, true, true, true),
            dCell('-', 1100, true, true, true),
            dCell('0.9676', 1100, true, true, true),
            dCell('-', 1100, true, true),
            dCell('-', 1462, true, true),
          ]}),
        ],
      }),
      sp(),

      p('* All 20 false negatives in Run 3 are HelloKitty launcher stub processes with only 16 I/O events (library initialization). The main encryption process is detected in every run. Per-run OOD MDR = 0%.'),
      sp(),

      subsec('4.6.3', 'Discussion'),
      sp(),
      p('The OOD evaluation provides a more realistic assessment of generalisation than single-family LOFO because it holds out an entire group of families rather than a single family, reducing the chance that the training set contains behaviourally similar families that compensate for the missing one. The CLEAR paper reports that sequential models (including uLSTM) exhibit smaller ID-to-OOD degradation ratios than tabular models (Random Forest, DeftPunk), attributing this to the ability of recurrent architectures to learn temporal patterns that generalise across encryption strategies rather than memorising family-specific feature distributions.'),
      sp(),
      p('The comparison between TRACE and the original CLEAR results should note the difference in MDR definition: CLEAR measures missed ransomware traffic volume at a fixed false alarm rate, while this thesis measures missed ransomware processes at a fixed probability threshold. The per-process metric is stricter in the sense that every process is weighted equally regardless of its I/O volume, making it more sensitive to short-lived or low-activity ransomware processes.'),
      sp(),

      caption('Figure 4.5  ID vs OOD comparison: MDR, MBD3, and AUC (3-group average)'),
      imgPara('ood_id_vs_ood_comparison.png', 520, 200),
      sp(),

      // ── 4.7 Mixed Workload Resilience ─────────────────────────────────────
      sec('4.7', 'Mixed Workload Resilience Evaluation'),
      sp(),
      subsec('4.7.1', 'Motivation and Methodology'),
      sp(),
      p('The evaluations in Sections 4.3 through 4.6 rely on offline metrics computed from recorded event traces. A production-grade detection system, however, must maintain its detection capability when ransomware executes concurrently with heavy legitimate I/O activity. Benign workloads generate substantial VFS event volume that increases the processing load on the uLSTM inference pipeline. This section evaluates TRACE under four levels of concurrent benign I/O to quantify the impact on detection latency, data loss exposure, and false positive behaviour.'),
      sp(),
      p('TRACE uses a shared BPF ring buffer (BPF_RINGBUF_OUTPUT, 32 MB) for event transfer from kernel to userspace. Unlike per-CPU perf buffers, the ring buffer is shared across all CPU cores, eliminating event loss caused by per-CPU buffer imbalance under asymmetric I/O load. A BPF-side per-CPU drop counter (BPF_PERCPU_ARRAY) tracks any events discarded when the ring buffer is full.'),
      sp(),
      p('All tests were conducted on the same isolated Ubuntu 24.04 guest VM used for real-time evaluation (Section 3.8), with TRACE deployed as a systemd service. For each test level, the VM was restored to a clean snapshot, the TRACE service was started, and a benign workload was launched and allowed to stabilise for 10 seconds before executing the BlackBasta ransomware sample (LOFO unseen family) against the target dataset. The four I/O levels were:'),
      sp(),
      p([
        new TextRun({ text: '(1) None: ', font: TNR, size: 24, bold: true }),
        new TextRun({ text: 'no background workload (baseline); ', font: TNR, size: 24 }),
        new TextRun({ text: '(2) Light: ', font: TNR, size: 24, bold: true }),
        new TextRun({ text: 'dd sequential write of 200 MB (single-threaded); ', font: TNR, size: 24 }),
        new TextRun({ text: '(3) Medium: ', font: TNR, size: 24, bold: true }),
        new TextRun({ text: 'fio random read/write of 1 GB with 4 concurrent jobs; ', font: TNR, size: 24 }),
        new TextRun({ text: '(4) Heavy: ', font: TNR, size: 24, bold: true }),
        new TextRun({ text: 'fio 4-job random I/O plus recursive find with MD5 checksumming plus cp -r of /usr/share/doc, generating sustained multi-source I/O contention.', font: TNR, size: 24 }),
      ], { noIndent: false }),
      sp(),

      subsec('4.7.2', 'Results'),
      sp(),

      // Table XII — Mixed Workload Results (ringbuf)
      ieeeCaption(12, 'Mixed workload resilience: BlackBasta detection under concurrent benign I/O'),
      new Table({
        width: { size: CW, type: WidthType.DXA },
        columnWidths: [1300, 1100, 1200, 1200, 1100, 1100, 1362],
        rows: [
          new TableRow({ children: [
            hCell('I/O Level',         1300),
            hCell('MDR (%)',           1100),
            hCell('Elapsed (s)',       1200),
            hCell('Write (KB)',        1200),
            hCell('Files Enc.',        1100),
            hCell('FP',               1100),
            hCell('Dropped',          1362),
          ]}),
          new TableRow({ children: [
            dCell('None',     1300, false, false, true),
            dCell('0.0',      1100, true,  false, true),
            dCell('1.49',     1200, true,  false),
            dCell('1,327.3',  1200, true,  false),
            dCell('73',       1100, true,  false),
            dCell('0',        1100, true,  false),
            dCell('0',        1362, true,  false),
          ]}),
          new TableRow({ children: [
            dCell('Light',    1300, false, true, true),
            dCell('0.0',      1100, true,  true, true),
            dCell('0.13',     1200, true,  true),
            dCell('452.0',    1200, true,  true),
            dCell('7',        1100, true,  true),
            dCell('0',        1100, true,  true),
            dCell('0',        1362, true,  true),
          ]}),
          new TableRow({ children: [
            dCell('Medium',   1300, false, false, true),
            dCell('0.0',      1100, true,  false, true),
            dCell('0.89',     1200, true,  false),
            dCell('183.0',    1200, true,  false),
            dCell('1',        1100, true,  false),
            dCell('0',        1100, true,  false),
            dCell('0',        1362, true,  false),
          ]}),
          new TableRow({ children: [
            dCell('Heavy',    1300, false, true, true),
            dCell('0.0',      1100, true,  true, true),
            dCell('0.83',     1200, true,  true),
            dCell('45.5',     1200, true,  true),
            dCell('1',        1100, true,  true),
            dCell('0',        1100, true,  true),
            dCell('0',        1362, true,  true),
          ]}),
        ],
      }),
      sp(),

      subsec('4.7.3', 'Analysis'),
      sp(),
      p('TRACE achieved MDR = 0.0% and zero false positives across all four I/O levels, confirming that the 3-layer detection pipeline (uLSTM probability, sustained-chunk confirmation, and heuristic filtering) is resilient to concurrent benign workload noise. The shared ring buffer recorded zero dropped events across all levels, validating the BPF_RINGBUF_OUTPUT design choice over per-CPU perf buffers for high-throughput mixed workloads.'),
      sp(),
      p('Detection latency ranged from 0.13 s (light) to 1.49 s (none), with data written before detection ranging from 45.5 KB (heavy) to 1,327.3 KB (none). The higher latency under the none workload is attributable to BlackBasta selective encryption producing a lower-density I/O signal when no concurrent benign activity is present; the model requires more chunks to accumulate sufficient evidence above the sustained-detection threshold. Under concurrent workloads, the interleaving of benign and malicious events across shared ring buffer delivery does not degrade detection because the uLSTM maintains independent per-PID hidden states: benign events from fio or dd are routed to their respective PID states and do not contaminate the ransomware process evaluation.'),
      sp(),
      p('The 3-layer pipeline effectively suppresses false positives from all benign write-heavy tools tested (fio, dd, cp, find). Despite fio generating millions of random write events under medium and heavy loads, none triggered a false alert. This is because the sustained-chunk requirement (3 consecutive high-probability chunks) filters out transient spikes, and the heuristic layer applies penalties for trusted process names and system binary paths.'),
      sp(),
      p('An additional false-positive resilience test was conducted using rsync, a common backup utility that produces sustained sequential write patterns similar to ransomware encryption. With rsync explicitly removed from the process blacklist, TRACE processed 9,993 events from an rsync -a operation copying approximately 3,000 files without triggering any alert (FP = 0). The heuristic layer correctly identified rsync as a trusted system binary writing to system paths, suppressing the detection despite the uLSTM assigning elevated probabilities to the write-heavy I/O pattern. This confirms that the 3-layer pipeline generalises beyond the specific tools used in mixed workload testing.'),
      sp(),
      p('These results demonstrate that TRACE maintains its detection guarantees under realistic mixed-workload conditions representative of a production Linux server, where the I/O subsystem handles simultaneous legitimate workloads alongside potential ransomware activity.'),
      sp(),

    ],
  }],
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync('chapter4_results.docx', buf);
  console.log('Saved: thesis/chapter4_results.docx');
});
