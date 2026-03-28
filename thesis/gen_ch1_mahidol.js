// gen_ch1_mahidol.js — Chapter 1 with Mahidol FOGS thesis template
// Template specs (from THESIS 2023.docx):
//   Paper  : A4  11906 × 16838 DXA
//   Margins: top=2126, bottom=1418, left=2126, right=1418
//   Body   : Times New Roman 12pt, line=360 (1.5), firstLine=480, justified
//   Header : right-aligned, TNR 12pt
//             odd  → "[Name] [Chapter] / [page]"
//             even → "Fac. of Grad. Studies, Mahidol Univ. M.Sc. (CSIT) / [page]"
// ─────────────────────────────────────────────────────────────────────────────
'use strict';
const {
  Document, Packer, Paragraph, TextRun,
  Table, TableRow, TableCell,
  Header, Footer, AlignmentType, HeadingLevel,
  BorderStyle, WidthType, ShadingType,
  PageNumber, PageBreak, LevelFormat,
} = require('docx');
const fs = require('fs');

// ── Constants ────────────────────────────────────────────────────────────────
const TNR  = 'Times New Roman';
const W    = 11906;          // A4 width DXA
const H    = 16838;          // A4 height DXA
const ML   = 2126;           // left margin  (3.75 cm)
const MR   = 1418;           // right margin (2.5 cm)
const MT   = 2126;           // top margin
const MB   = 1418;           // bottom margin
const CW   = W - ML - MR;   // content width = 8362 DXA

// ── Helpers ──────────────────────────────────────────────────────────────────
const bdrTop = { style: BorderStyle.SINGLE, size: 2, color: '000000' };
const bdrBot = { style: BorderStyle.SINGLE, size: 2, color: '000000' };
const bdrThin = { style: BorderStyle.SINGLE, size: 1, color: '000000' };
const bdrNone = { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' };
const allB = { top: bdrThin, bottom: bdrThin, left: bdrNone, right: bdrNone };
const cm   = { top: 80, bottom: 80, left: 120, right: 120 };

/** Body paragraph — justified, 1.5 line, first-line indent */
function p(text, opts = {}) {
  const runs = Array.isArray(text)
    ? text
    : [new TextRun({ text, font: TNR, size: 24, ...opts.run })];
  return new Paragraph({
    alignment: opts.align || AlignmentType.JUSTIFIED,
    spacing: { line: 360, lineRule: 'auto', before: 0, after: 0 },
    indent:  opts.noIndent ? {} : { firstLine: 480 },
    children: runs,
  });
}

/** Chapter heading — UPPERCASE bold centered */
function chapterTitle(text) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { line: 360, lineRule: 'auto', before: 0, after: 360 },
    indent:  { firstLine: 0 },
    children: [new TextRun({ text, font: TNR, size: 24, bold: true, allCaps: true })],
  });
}

/** Section heading (1.x) — bold, left, no first-line indent */
function sec(num, title) {
  return new Paragraph({
    alignment: AlignmentType.LEFT,
    spacing: { line: 360, lineRule: 'auto', before: 360, after: 0 },
    indent:  { firstLine: 0 },
    children: [new TextRun({ text: `${num}  ${title}`, font: TNR, size: 24, bold: true })],
  });
}

/** Sub-section heading (1.x.x) — bold, left, no first-line indent */
function subsec(num, title) {
  return new Paragraph({
    alignment: AlignmentType.LEFT,
    spacing: { line: 360, lineRule: 'auto', before: 240, after: 0 },
    indent:  { firstLine: 0 },
    children: [new TextRun({ text: `${num}  ${title}`, font: TNR, size: 24, bold: true })],
  });
}

/** Empty line */
function sp() {
  return new Paragraph({
    spacing: { line: 360, lineRule: 'auto', before: 0, after: 0 },
    children: [],
  });
}

/** Bullet item */
function bullet(text) {
  return new Paragraph({
    numbering: { reference: 'bullets', level: 0 },
    spacing: { line: 360, lineRule: 'auto' },
    children: [new TextRun({ text, font: TNR, size: 24 })],
  });
}

/** Objective / numbered item */
function item(num, text) {
  return new Paragraph({
    alignment: AlignmentType.JUSTIFIED,
    spacing: { line: 360, lineRule: 'auto', before: 0, after: 0 },
    indent:  { left: 720, hanging: 720 },
    children: [
      new TextRun({ text: `(${num})`, font: TNR, size: 24, bold: true }),
      new TextRun({ text: `\t${text}`, font: TNR, size: 24 }),
    ],
  });
}

/** Table header cell */
function hCell(text, w) {
  return new TableCell({
    borders: allB, margins: cm,
    width: { size: w, type: WidthType.DXA },
    borders: { top: bdrTop, bottom: bdrBot, left: bdrNone, right: bdrNone },
    children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [new TextRun({ text, font: TNR, size: 22, bold: true,  })],
    })],
  });
}

/** Table data cell */
function dCell(text, w, center = false, alt = false) {
  return new TableCell({
    borders: allB, margins: cm,
    width: { size: w, type: WidthType.DXA },
    
    children: [new Paragraph({
      alignment: center ? AlignmentType.CENTER : AlignmentType.LEFT,
      children: [new TextRun({ text, font: TNR, size: 22 })],
    })],
  });
}

/** Mahidol header (right-aligned) */
function makeHeader(line1, line2 = null) {
  return new Header({
    children: [new Paragraph({
      alignment: AlignmentType.RIGHT,
      spacing: { line: 360, lineRule: 'auto' },
      children: line2
        ? [new TextRun({ text: `${line1} / `, font: TNR, size: 22 }),
           new TextRun({ children: [PageNumber.CURRENT], font: TNR, size: 22 })]
        : [new TextRun({ text: `${line1} / `, font: TNR, size: 22 }),
           new TextRun({ children: [PageNumber.CURRENT], font: TNR, size: 22 })],
    })],
  });
}

// ── Document ─────────────────────────────────────────────────────────────────
const doc = new Document({
  numbering: {
    config: [{
      reference: 'bullets',
      levels: [{
        level: 0,
        format: LevelFormat.BULLET,
        text: '\u2022',
        alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 720, hanging: 360 } } },
      }],
    }],
  },
  sections: [{
    properties: {
      page: {
        size:   { width: W, height: H },
        margin: { top: MT, right: MR, bottom: MB, left: ML,
                  header: 1418, footer: 709, gutter: 0 },
      },
    },
    headers: {
      default: makeHeader('Fac. of Grad. Studies, Mahidol Univ.  M.Sc. (CSIT)'),
      first:   makeHeader('Fac. of Grad. Studies, Mahidol Univ.  M.Sc. (CSIT)'),
    },
    children: [

      // ── CHAPTER TITLE ───────────────────────────────────────────────────
      chapterTitle('CHAPTER 1'),
      chapterTitle('INTRODUCTION'),
      sp(),

      // ── 1.1 ─────────────────────────────────────────────────────────────
      sec('1.1', 'Background and Motivation'),
      sp(),
      p('Ransomware has emerged as one of the most destructive categories of malware threatening organizations worldwide. Unlike traditional data-theft malware that exfiltrates information covertly, ransomware encrypts victim files and demands payment for decryption keys, causing immediate and quantifiable damage. According to industry reports, global ransomware damages exceeded USD 30 billion in 2023, with attack frequency doubling year-over-year. High-profile incidents targeting critical infrastructure, healthcare systems, and government entities have demonstrated that ransomware poses not only financial but also public-safety risks.'),
      sp(),
      p('Linux-based systems have become increasingly prominent ransomware targets. The widespread adoption of Linux in cloud infrastructure, enterprise servers, and virtualization platforms — particularly VMware ESXi hypervisors — has made it an attractive attack surface. Modern ransomware families such as Akira, BlackBasta, IceFire, and Lockbit have developed Linux-specific variants engineered to exploit the file-system semantics of ext4 and XFS volumes. Because Linux servers often host high-value data repositories, a single successful ransomware execution can encrypt terabytes of data within minutes.'),
      sp(),
      p('Existing ransomware detection approaches on Linux fall into two broad categories: signature-based detection and behavior-based detection. Signature-based methods rely on cryptographic hashes or byte-pattern matching and are rendered ineffective by minor code obfuscation or re-compilation. Behavior-based methods analyze process activity patterns, but many rely on user-space monitoring tools that introduce significant overhead or require kernel module modifications that break compatibility with modern Linux kernels. Furthermore, most published detection systems were designed and evaluated against Windows ransomware behavior and do not generalize to Linux-specific encryption patterns.'),
      sp(),
      p('A particularly challenging evasion technique is selective encryption, in which a ransomware process encrypts only partial regions of each file rather than overwriting it entirely. BlackBasta, for example, writes fixed 8,191-byte chunks and deliberately skips the file header in 67.3% of victim files. This behavior produces an I/O footprint that closely resembles legitimate database compaction or log-rotation workloads, causing threshold-based and entropy-based detectors to fail. The need for detectors that reason over the temporal sequence of I/O operations — rather than aggregate volume statistics — is therefore acute.'),
      sp(),
      p('The extended Berkeley Packet Filter (eBPF) subsystem offers a compelling foundation for Linux security monitoring. eBPF programs execute in a sandboxed kernel environment with near-zero overhead, providing access to file-system events at the VFS (Virtual File System) layer without requiring kernel patches or module loading. This enables real-time, per-process event capture with sub-microsecond timestamping precision, far surpassing what is achievable through audit frameworks such as auditd or inotify. Despite these advantages, eBPF-based approaches to ransomware detection remain underexplored, and no published system combines eBPF event capture with stateful sequence modeling for Linux ransomware detection.'),
      sp(),
      p('This thesis addresses these gaps by proposing TRACE: a real-time two-stage ransomware detection system that integrates eBPF kernel instrumentation with a stateful micro-LSTM (uLSTM) sequence classifier. The system captures file I/O events at the VFS layer, encodes them into compact 10-bit behavioral tokens, and classifies processes in a stateful, streaming manner. A secondary behavioral feature classifier provides additional discrimination for processes flagged by the primary model, reducing false positives while maintaining high recall.'),
      sp(),

      // ── 1.2 ─────────────────────────────────────────────────────────────
      sec('1.2', 'Problem Statement'),
      sp(),
      p('Despite significant research interest in ransomware detection, three fundamental problems remain unresolved in the context of Linux system security:'),
      sp(),
      p('Problem 1: Evasive Encryption Strategies.  Modern ransomware families employ selective and partial-file encryption strategies specifically designed to evade I/O-volume-based detectors. BlackBasta encrypts fixed 8,191-byte chunks rather than complete files and deliberately skips file headers to reduce its I/O footprint. These behaviors produce event streams that closely resemble legitimate database compaction or log-rotation workloads, making threshold-based and entropy-based detectors unreliable.'),
      sp(),
      p('Problem 2: Lack of Stateful, Streaming Detection.  Ransomware behavior evolves over time: an encryption campaign may begin slowly, accelerate, then pause. Detection systems that analyze fixed time windows or static feature snapshots miss this temporal dimension. A detector that observes only the first 1,000 events of a process cannot distinguish an early-stage ransomware from a benign file indexer. Effective detection requires stateful models that maintain process context across the full execution lifetime.'),
      sp(),
      p('Problem 3: Limited Generalization to Unseen Families.  Ransomware families continuously evolve. A detection system trained only on known families provides weak assurance against novel strains. Existing learning-based approaches rarely evaluate zero-day generalization rigorously, and those that do typically report aggregate metrics that obscure per-family weaknesses. The research community lacks a standardized evaluation framework for Linux ransomware that measures both detection latency and data-loss severity.'),
      sp(),

      // ── 1.3 ─────────────────────────────────────────────────────────────
      sec('1.3', 'Research Objectives'),
      sp(),
      p('This thesis pursues the following research objectives:'),
      sp(),
      item(1, 'Design and implement a low-overhead eBPF sensor for real-time file I/O event capture at the Linux VFS layer, capable of monitoring all active processes simultaneously with sub-millisecond latency.'),
      item(2, 'Develop a compact 10-bit tokenization scheme that encodes five behavioral dimensions of each I/O event (inter-event timing, transfer size, operation type, file offset, and auxiliary flags including RENAME) into a 1,024-token vocabulary, enabling embedding-based sequence modeling without continuous feature normalization.'),
      item(3, 'Train and evaluate a stateful micro-LSTM (uLSTM) classifier using Truncated Backpropagation Through Time (TBPTT) that preserves per-process hidden state across arbitrary event stream lengths for real-time, streaming detection.'),
      item(4, 'Design a two-stage detection pipeline in which a high-recall Stage 1 uLSTM classifier escalates suspicious processes to a lightweight Stage 2 behavioral feature classifier (WaR_approx, RENAME_rate, Write_ratio), reducing false positives without sacrificing recall.'),
      item(5, 'Evaluate the system under a Leave-One-Family-Out (LOFO) protocol across ten Linux ransomware families, reporting both standard classification metrics and domain-specific metrics: Missed Detection Rate (MDR) and 75th-percentile Bytes-to-Detection (MBD3).'),
      sp(),

      // ── 1.4 ─────────────────────────────────────────────────────────────
      sec('1.4', 'Research Questions'),
      sp(),
      p('The thesis is guided by the following research questions:'),
      sp(),
      p('RQ1:  Can a stateful uLSTM model trained exclusively on compact 10-bit I/O tokens detect ransomware processes with low Missed Detection Rate (MDR) across ten diverse Linux ransomware families using Leave-One-Family-Out evaluation?', { run: { italic: false } }),
      sp(),
      p('RQ2:  Does BlackBasta\'s selective partial-file encryption strategy cause Stage 1 uLSTM detection to fail when BlackBasta is treated as an unseen family? If so, can the Stage 2 auxiliary feature classifier (WaR_approx, RENAME_rate, Write_ratio) recover detection performance?'),
      sp(),
      p('RQ3:  What is the MBD3 — the 75th-percentile of bytes encrypted before a process is first flagged — for each ransomware family? How does MBD3 correlate with behavioral characteristics such as encryption speed, write-size distribution, and RENAME frequency?'),
      sp(),

      // ── 1.5 ─────────────────────────────────────────────────────────────
      sec('1.5', 'Scope and Limitations'),
      sp(),
      subsec('1.5.1', 'Scope'),
      sp(),
      p('This research is scoped to file-system ransomware targeting Linux environments running Ubuntu 22.04 LTS (kernel 5.15 LTS). The detection system operates at the VFS layer and monitors six operation types: file read, write, open, close, rename, and delete. Ten ransomware families are studied: Akira, BlackBasta, Guunra, HelloKitty, IceFire, Lockbit, Monti, Nitrogen, RansomEXX, and Sodinokibi. Data collection was performed on a dedicated bare-metal testbed to ensure accurate event attribution and reproducible timing.'),
      sp(),
      p('The scope covers offline training on systematically collected datasets, Leave-One-Family-Out evaluation for zero-day generalization testing, and the design of a real-time inference architecture compatible with the eBPF sensor. Integration with a live production eBPF deployment for end-to-end real-time validation is described architecturally but deferred as future work.'),
      sp(),
      subsec('1.5.2', 'Limitations'),
      sp(),
      p('Network-propagating ransomware (worms) that spread via SMB or SSH are outside the scope of this study, as the sensor operates at the local VFS layer only. Ransomware that operates entirely in memory without file I/O (fileless ransomware) cannot be detected by the proposed system. BlackBasta\'s selective encryption behavior represents a known detection challenge: Stage 1 accuracy on BlackBasta as an unseen family may be lower than for other families due to its atypical I/O volume characteristics; this is treated as a primary limitation and discussed in Chapter 5. The current CPU-only training configuration processes one process at a time (batch size 1); GPU-accelerated training with larger batch sizes is demonstrated in a supplementary Colab notebook but is not used for the primary evaluation.'),
      sp(),

      // ── 1.6 ─────────────────────────────────────────────────────────────
      sec('1.6', 'Research Contributions'),
      sp(),
      p('This thesis makes the following contributions to the field of Linux ransomware detection:'),
      sp(),
      p('Contribution 1: TRACE System.  A complete, deployable two-stage ransomware detection system combining eBPF kernel instrumentation with stateful LSTM-based sequence classification for Linux. The system is designed for real-time operation and requires no kernel patches or privilege escalation beyond the standard CAP_BPF capability.'),
      sp(),
      p('Contribution 2: 10-bit I/O Event Tokenization.  A novel compact tokenization scheme that encodes five behavioral dimensions of each file I/O event into a 10-bit token pair, enabling efficient embedding-based sequence modeling with a vocabulary of only 1,024 entries, suitable for embedded or resource-constrained deployments.'),
      sp(),
      p('Contribution 3: Multi-Family Linux Ransomware Dataset.  A systematically collected and quality-audited dataset of eBPF file I/O traces from ten Linux ransomware families under three experimental conditions (Ransomware-only, Mixed workload, Benign-only), comprising 432 labeled Parquet files with process-level annotations.'),
      sp(),
      p('Contribution 4: Empirical Analysis of BlackBasta Selective Encryption.  A data-driven characterization of BlackBasta\'s selective encryption strategy based on raw I/O trace analysis, confirming fixed 8,191-byte write clustering, header-skipping behavior (67.3% of victim files), and inverted class imbalance relative to other families. This analysis provides an empirical foundation for discussing evasion-aware detection.'),
      sp(),
      p('Contribution 5: Two-Stage Pipeline with Domain-Specific Evaluation.  A two-stage architecture combining high-recall sequence classification (Stage 1) with interpretable behavioral feature analysis (Stage 2), evaluated using domain-specific metrics MDR and MBD3 that directly quantify operational impact in terms of missed attacks and data damage before detection.'),
      sp(),

      // ── 1.7 ─────────────────────────────────────────────────────────────
      sec('1.7', 'Thesis Organization'),
      sp(),
      p('The remainder of this thesis is organized as follows:'),
      sp(),

      // Thesis organization table
      new Table({
        width: { size: CW, type: WidthType.DXA },
        columnWidths: [2000, 6362],
        rows: [
          new TableRow({ children: [hCell('Chapter', 2000), hCell('Content', 6362)] }),
          ...([
            ['Chapter 2', 'Background and Literature Review. Presents the theoretical foundations of ransomware behavior, eBPF kernel instrumentation, LSTM sequence modeling, and a survey of related work in behavior-based malware detection.'],
            ['Chapter 3', 'Methodology. Describes the system architecture, dataset collection procedures, 10-bit tokenization scheme, uLSTM model design, two-stage pipeline architecture, and evaluation metrics.'],
            ['Chapter 4', 'Experimental Results. Reports classification performance, MDR and MBD3 metrics, per-family confusion matrices, and Stage 2 feature importance analysis across LOFO evaluation rounds.'],
            ['Chapter 5', 'Discussion, Limitations, and Future Work. Interprets results in the context of real-world deployment, discusses the BlackBasta detection challenge as a limitation, and identifies future research directions.'],
            ['Chapter 6', 'Conclusion. Summarizes the contributions and key findings of the thesis.'],
          ].map(([ch, desc], i) => new TableRow({ children: [
            dCell(ch,   2000, false, i%2===1),
            dCell(desc, 6362, false, i%2===1),
          ]}))),
        ],
      }),
      sp(),

      new Paragraph({ children: [new PageBreak()] }),
    ],
  }],
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync('D:/MyProject/thesis/chapter1_introduction.docx', buf);
  console.log('Done: chapter1_introduction.docx (Mahidol template)');
});
