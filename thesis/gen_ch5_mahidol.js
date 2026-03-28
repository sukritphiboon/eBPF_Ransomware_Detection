// gen_ch5_mahidol.js — Chapter 5: Conclusion (Mahidol FOGS template)
'use strict';
const {
  Document, Packer, Paragraph, TextRun,
  Table, TableRow, TableCell,
  Header, AlignmentType,
  BorderStyle, WidthType, ShadingType,
  PageNumber,
} = require('docx');
const fs = require('fs');

const TNR = 'Times New Roman';
const W   = 11906; const H = 16838;
const ML  = 2126;  const MR = 1418;
const MT  = 2126;  const MB = 1418;
const CW  = W - ML - MR; // 8362

const bdrTop = { style: BorderStyle.SINGLE, size: 2, color: '000000' };
const bdrBot = { style: BorderStyle.SINGLE, size: 2, color: '000000' };
const bdrThin = { style: BorderStyle.SINGLE, size: 1, color: '000000' };
const bdrNone = { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' };
const allB = { top: bdrThin, bottom: bdrThin, left: bdrNone, right: bdrNone };
const cm   = { top: 80, bottom: 80, left: 120, right: 120 };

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
function dCell(text, w, center = false, alt = false, bold = false) {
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
      chapterTitle('CHAPTER 5'),
      chapterTitle('CONCLUSION'),
      sp(),

      // ── 5.1 Summary of Findings ───────────────────────────────────────────
      sec('5.1', 'Summary of Findings'),
      sp(),

      p('This thesis investigated the feasibility of real-time ransomware detection on Linux systems using eBPF-based I/O event streams processed by a stateful micro-LSTM (uLSTM) model. The system, named TRACE, extends the CLEAR framework (Bringoltz et al., 2025) — originally demonstrated on Windows NVMe command streams — to the Linux operating system by replacing the NVMe-level data collection layer with an eBPF sensor that captures VFS-level I/O operations (write, open, and rename) at process granularity.'),
      sp(),

      p('The primary research objective was to achieve a low Missed Detection Rate (MDR) on ransomware families not seen during training, thereby demonstrating zero-day detection capability. The key findings are summarised as follows.'),
      sp(),

      subsec('5.1.1', 'Stage 1: Stateful micro-LSTM Detection'),
      sp(),

      p('The Stage 1 uLSTM model, trained on 9 ransomware families using a proper 3-way split (train/val/test) and evaluated on the held-out BlackBasta family under a Leave-One-Family-Out (LOFO) protocol, achieved MDR = 0.0% with a decision threshold of 0.30. All 37 BlackBasta malware processes were detected during streaming evaluation (TP = 37, FN = 0), and the ROC-AUC reached 0.9966, confirming near-perfect discriminability between benign and malicious I/O patterns. The Precision of 78.7% (FP = 10) demonstrates that Stage 1 alone produces sufficiently few false positives for practical deployment. The model architecture is compact (182,849 trainable parameters), suitable for deployment on resource-constrained endpoints.'),
      sp(),

      p('The 10-bit tokenisation scheme — encoding delta-time, size, opcode, offset, and auxiliary behavioural bits (RENAME, Write-after-Read, Read-after-Read) into a vocabulary of 1,024 tokens — proved sufficient to capture the I/O behavioural signal even from BlackBasta, a family that deliberately attenuates its encryption footprint through selective partial writes of exactly 8,191 bytes. Notably, the eBPF sensor captured only three of six defined opcodes (WRITE, OPEN, and RENAME); READ, CLOSE, and DELETE events were absent from the entire dataset, meaning the WaR and RaR auxiliary bits carry no signal and the 1-bit opcode field effectively encodes WRITE versus non-WRITE. Despite this reduced effective information capacity, the remaining features — particularly delta-time, write size quantisation, offset patterns, and the RENAME flag — provided sufficient discriminative power for detection.'),
      sp(),

      subsec('5.1.2', 'False-Positive Reduction'),
      sp(),
      p('The retrained model achieves Precision = 78.7% with only 10 false positives, a substantial reduction from the preliminary run (417 FP). For real-time deployment, a 3-layer detection pipeline further reduces false positives through sustained-chunk consistency checks and heuristic verification based on process reputation, binary path, and file path analysis. This eliminates the need for a separate false-positive filtering stage.'),
      sp(),

      subsec('5.1.3', 'LOFO All-Family Evaluation'),
      sp(),

      p('A comprehensive evaluation across all 10 families demonstrated that TRACE achieves per-run MDR = 0.0% on all 10 families. At the per-process level, 9 of 10 families achieve MDR = 0.0%. HelloKitty exhibits per-process MDR = 20.0% (6 of 30 processes missed), but all 6 are launcher stub processes (16 I/O events each) that perform only library initialization without encryption activity. Empirical analysis of 14 independent runs confirmed that these stubs write zero bytes to victim files, so missing them has no impact on data loss (MBD3 unaffected). The Sodinokibi MDR of 45.16% reported in the preliminary evaluation was resolved through event-level relabeling, which corrected PID-based mislabeling of system processes (dpkg, snap, uname) as malware.'),
      sp(),

      subsec('5.1.4', 'MBD3 and Data Loss Exposure'),
      sp(),

      p('The MBD3 (P75 bytes written at first detection) for BlackBasta was 7,199 KB (approximately 7 MB), an 11.7x improvement over the preliminary run (83,990 KB). Real-time deployment testing demonstrated even faster detection: BlackBasta was quarantined within 0.21 seconds with only 781 KB written, and Braincipher (a zero-day family not in the training set) was quarantined within 3.07 seconds with 38.5 MB written. Families employing full-file encryption (e.g., Lockbit, Monti) achieved MBD3 values of approximately 800 KB.'),
      sp(),

      // ── 5.2 Comparison with CLEAR Paper ───────────────────────────────────
      sec('5.2', 'Comparison with the CLEAR Framework'),
      sp(),

      p('The original CLEAR paper (Bringoltz et al., 2025) reported MDR = 0.36% and MBD3 = 50 KB for the uLSTM model on Windows NVMe command streams, evaluated over 47 ransomware families with 137 variants. Direct numerical comparison with TRACE is not appropriate due to three fundamental differences in experimental design.'),
      sp(),

      p('First, the CLEAR MDR metric is defined as the fraction of missed ransomware traffic volume at a fixed false alarm rate (FAR = 1 per 50 GiB), whereas this thesis defines MDR as the fraction of missed ransomware processes. The per-volume metric is more forgiving because a single high-volume ransomware workload that is detected contributes substantially to the numerator, while the per-process metric treats every process equally regardless of its I/O volume.'),
      sp(),

      p('Second, the CLEAR dataset contains 47 families with 137 variants clustered via TLSH similarity, providing substantially greater behavioural diversity during training. This thesis uses 10 families with no variant clustering, meaning the model observes fewer distinct encryption strategies during training.'),
      sp(),

      p('Third, the CLEAR data collection captures NVMe block-level commands on Windows, while this thesis captures VFS-level system calls on Linux via eBPF. The two instrumentation layers observe different levels of the storage stack, producing distinct signal characteristics despite using identical tokenisation and model architecture.'),
      sp(),

      p('Despite these differences, the fact that TRACE achieves MDR = 0.0% on 8 of 10 families using only 10 families for training supports the central hypothesis that the CLEAR tokenisation and uLSTM architecture transfer successfully to a Linux eBPF-based data collection environment.'),
      sp(),

      // ── 5.3 Limitations ───────────────────────────────────────────────────
      sec('5.3', 'Limitations'),
      sp(),

      subsec('5.3.1', 'Short-Lived Process Limitation'),
      sp(),

      p('The per-process MDR metric can be misleading for families that spawn short-lived launcher processes. HelloKitty consistently forks a 16-event stub process alongside its main encryption process. These stubs (library initialization only, zero victim file writes) are below the minimum event threshold for reliable LSTM classification. At the per-run level, every HelloKitty attack is detected through its main encryption process (per-run MDR = 0%). This limitation is inherent to per-process classification and could be addressed through process-tree-level aggregation in future work.'),
      sp(),

      subsec('5.3.2', 'Limited Family Diversity'),
      sp(),

      p('The dataset contains 10 ransomware families, compared to CLEAR\'s 47. Families that employ novel evasion strategies not represented in the training set (e.g., intermittent encryption with long idle periods, or ransomware that operates entirely through memory-mapped I/O without explicit VFS calls) may evade the current tokenisation scheme entirely. The LOFO evaluation demonstrates generalisation within the observed behavioural space but cannot guarantee coverage of strategies outside it.'),
      sp(),

      subsec('5.3.3', 'Elevated MBD3 for Selective-Encryption Families'),
      sp(),

      p('The MBD3 of 55 MB for BlackBasta and 8 MB for Akira, while substantially improved over preliminary runs, remain elevated compared to the sub-1 MB values achieved for full-encryption families. In a real-world deployment, 55 MB of encrypted data before first alert may represent significant data loss depending on the file types and sizes in the victim directory. Reducing MBD3 for selective-encryption families requires either richer tokenisation (to capture partial-write patterns more explicitly) or a complementary detection mechanism that monitors file content entropy changes.'),
      sp(),

      subsec('5.3.4', 'Single Operating System'),
      sp(),

      p('All data collection and evaluation were conducted on Ubuntu 24.04 LTS running as a VirtualBox guest. The findings may not generalise to other Linux distributions, kernel versions, or filesystem configurations. Furthermore, the eBPF sensor captures only VFS-level events; ransomware that operates at a lower level (e.g., direct block device I/O) or uses userspace encryption libraries without triggering VFS operations would not be visible to the sensor.'),
      sp(),

      subsec('5.3.5', 'Virtual Machine Environment'),
      sp(),

      p('The use of VirtualBox for data collection introduces a virtualisation layer between the malware and the physical storage hardware. While eBPF hooks at the VFS level are not directly affected by the virtualisation backend, the I/O scheduling and timing characteristics may differ from bare-metal deployment, potentially affecting the delta-time component of the tokenisation.'),
      sp(),

      subsec('5.3.6', 'Incomplete OpCode Coverage in eBPF Sensor'),
      sp(),

      p('A post-hoc quality audit of the dataset revealed that the eBPF sensor captured only three of the six defined VFS-level opcodes: WRITE (OpCode 1, 220.7 million events), OPEN (OpCode 2, 544.7 million events), and RENAME (OpCode 5, 21.5 million events). READ (OpCode 0), CLOSE (OpCode 3), and DELETE (OpCode 6) were entirely absent from all 469 parquet files, totalling zero events across approximately 794 million rows. This absence is attributable to the sensor design, which attached eBPF probes to vfs_write, security_file_open, and vfs_rename kernel functions but did not include probes for vfs_read, filp_close, or vfs_unlink.'),
      sp(),

      p('This limitation has three consequences for the tokenisation scheme. First, the 1-bit opcode_q field in Token1, designed to distinguish READ from WRITE, effectively encodes WRITE versus non-WRITE (i.e., OPEN), reducing its discriminative utility. Second, the Write-after-Read (WaR) and Read-after-Read (RaR) auxiliary bits in Token2 are always zero, rendering two of the three auxiliary bits uninformative; only the RENAME bit carries signal. Third, the model cannot learn read-before-encrypt or close-after-write sequential patterns that may characterise certain ransomware families. Despite these constraints, the system achieved MDR = 0.0% on 8 of 10 families, suggesting that write-size distribution, temporal dynamics, and RENAME behaviour carry sufficient signal for detection. Future sensor versions should include vfs_read and filp_close probes to enable the full tokenisation capacity.'),
      sp(),

      // ── 5.4 Recommendations ───────────────────────────────────────────────
      sec('5.4', 'Recommendations'),
      sp(),

      p('Based on the findings and limitations of this study, the following deployment recommendations are proposed.'),
      sp(),

      p([
        new TextRun({ text: 'Zero-day mode: ', font: TNR, size: 24, bold: true }),
        new TextRun({ text: 'Use Stage 1 uLSTM alone with threshold 0.30 (offline evaluation) or 0.85 with sustained-3-chunk and heuristic checks (real-time deployment). The retrained model achieves MDR = 0.0% with only 10 false positives (Precision = 78.7%), eliminating the need for Stage 2 filtering in most scenarios.', font: TNR, size: 24 }),
      ]),
      sp(),

      p([
        new TextRun({ text: 'Known-family mode: ', font: TNR, size: 24, bold: true }),
        new TextRun({ text: 'For real-time deployment, use the 3-layer detection pipeline: uLSTM probability threshold (0.85) followed by sustained-chunk check (3 consecutive chunks) followed by heuristic verification (trusted process, system binary, path analysis). This pipeline achieved zero false positives in live testing while detecting BlackBasta (0.21s), HelloKitty (0.15s), and Braincipher (3.07s) in real-time.', font: TNR, size: 24 }),
      ]),
      sp(),

      p([
        new TextRun({ text: 'Hybrid mode: ', font: TNR, size: 24, bold: true }),
        new TextRun({ text: 'Deploy with automatic quarantine (SIGSTOP). Upon detection, the system immediately suspends the ransomware process, logs affected files with forensic categorisation (encrypted, targeted, ransom notes), and optionally creates filesystem snapshots for recovery. The web dashboard enables real-time monitoring with network activity tracking (TCP connections, DNS queries) for C2 detection.', font: TNR, size: 24 }),
      ]),
      sp(),

      // ── 5.5 Future Work ───────────────────────────────────────────────────
      sec('5.5', 'Future Work'),
      sp(),

      subsec('5.5.1', '12-Bit Token Layout'),
      sp(),

      p('The current 10-bit tokenisation allocates 3 auxiliary bits for RENAME, Write-after-Read (WaR), and Read-after-Read (RaR) flags. A 12-bit layout (VOCAB = 4,096) would permit additional bits for Write-after-Write (WaW) patterns and a 2-bit opcode field (covering READ, WRITE, OPEN, and CLOSE explicitly), as well as improved region-overlap detection through finer offset quantisation. Preliminary analysis suggests that WaW patterns are a strong signal for selective-encryption families like BlackBasta, where repeated partial writes to sequential offsets within the same file produce distinctive WaW sequences not captured by the current tokenisation.'),
      sp(),

      subsec('5.5.2', 'Expanded Family Coverage'),
      sp(),

      p('The current dataset of 10 families, while covering diverse encryption strategies (full-file, selective, header-skipping), does not include several prominent ransomware families active in 2024-2025 (e.g., LockBit 3.0 variants, Royal/BlackSuit, Play, Cl0p). Expanding the dataset to 30 or more families, ideally with variant clustering similar to CLEAR\'s TLSH-based approach, would strengthen the generalisation claims and enable more robust OOD evaluation with larger group sizes.'),
      sp(),

      subsec('5.5.3', 'Secondary Classification Stage'),
      sp(),

      p('A secondary classification stage using aggregate process-level features (e.g., write-size entropy, I/O velocity variance, file-extension diversity) could further reduce false positives in scenarios requiring near-zero FP tolerance. Preliminary experiments with a Random Forest classifier showed that aggregate features based on RENAME_rate are effective for known families but fail on families with near-zero RENAME behaviour (e.g., BlackBasta selective encryption). Future work should explore more robust feature sets that do not depend on family-specific behavioural signatures, potentially incorporating Progressive Monitoring where heavyweight features (entropy computation, byte-range overlap analysis) are computed only for processes already flagged as suspicious by the primary uLSTM model.'),
      sp(),

      subsec('5.5.4', 'Windows Cross-Platform Comparison'),
      sp(),

      p('A direct comparison between the Linux eBPF-based TRACE and the original Windows NVMe-based CLEAR system on the same ransomware families would quantify the impact of the data collection layer on detection performance. This requires executing the same malware samples on both platforms with equivalent monitoring instrumentation, controlling for differences in filesystem semantics (ext4 vs NTFS) and I/O scheduling.'),
      sp(),

      subsec('5.5.5', 'Production Deployment Considerations'),
      sp(),

      p('Moving from research evaluation to production deployment requires addressing several engineering challenges: (1) continuous model update with newly observed families without full retraining, (2) integration with existing Linux security frameworks (e.g., SELinux, AppArmor) for automated response, (3) performance benchmarking of the eBPF sensor overhead on production workloads, and (4) a feedback mechanism for false-positive correction that updates the model incrementally. The stateful per-process architecture of the uLSTM is well-suited to incremental deployment, as each process is evaluated independently and does not require global state coordination.'),
      sp(),

      subsec('5.5.6', 'In-Kernel Tokenisation'),
      sp(),

      p('The current architecture transmits full I/O event records (approximately 400 bytes per event including 7-level dentry path, PID, offset, size, and opcode) from kernel to userspace via the BPF ring buffer. An alternative design would perform tokenisation directly within the eBPF program, emitting only a 4-byte token pair (two 10-bit tokens packed into two uint16 fields) per event. This would reduce ring buffer throughput by approximately 100x, virtually eliminating buffer overflow under any workload intensity. However, in-kernel tokenisation is incompatible with the current 3-layer detection pipeline: the heuristic layer (Layer 3) requires full event metadata (process name, file path, binary path) that would be lost if only tokens were transmitted. Implementing this optimisation would require a dual-channel architecture — a high-throughput token channel for the uLSTM and a separate metadata channel for heuristic verification — which is left for future work.'),
      sp(),

      // ── 5.6 Concluding Remarks ────────────────────────────────────────────
      sec('5.6', 'Concluding Remarks'),
      sp(),

      p('This thesis has demonstrated that the CLEAR tokenisation and uLSTM architecture, originally developed for Windows NVMe command streams, can be successfully adapted to Linux VFS-level I/O events captured via eBPF. The resulting TRACE system achieves MDR = 0.0% on a zero-day ransomware family (BlackBasta) using a compact model of fewer than 200,000 parameters, confirming the viability of lightweight, process-level ransomware detection on Linux endpoints.'),
      sp(),

      p('The system was validated through both offline evaluation (LOFO, OOD 3-group) and real-time deployment testing on live ransomware. The real-time prototype, featuring a web dashboard with eBPF-based I/O and network monitoring, successfully detected and quarantined BlackBasta, HelloKitty, and Braincipher (zero-day) within sub-second to 3-second response times. The per-family LOFO evaluation confirms that most families are detected with MDR = 0.0%, while the OOD evaluation demonstrates generalization to unseen family groups (average OOD MDR = 4.17%, with all false negatives attributable to HelloKitty stub processes).'),
      sp(),

      p('The contribution of this work lies in bridging the gap identified in the CLEAR paper — the lack of ransomware detection research on the Linux operating system — by providing a complete pipeline from eBPF data collection through tokenisation, model training, and evaluation, with reproducible results on a curated 10-family dataset. The code, dataset, and trained models are publicly available to support future research in this direction.'),
      sp(),

    ],
  }],
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync('chapter5_conclusion.docx', buf);
  console.log('Saved: thesis/chapter5_conclusion.docx');
});
