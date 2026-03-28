// gen_ch2_mahidol.js — Chapter 2 with Mahidol FOGS thesis template
'use strict';
const {
  Document, Packer, Paragraph, TextRun,
  Table, TableRow, TableCell,
  Header, AlignmentType,
  BorderStyle, WidthType, ShadingType,
  PageNumber, PageBreak, LevelFormat,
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
  numbering: {
    config: [{
      reference: 'bullets',
      levels: [{ level: 0, format: LevelFormat.BULLET, text: '\u2022',
        alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 720, hanging: 360 } } } }],
    }],
  },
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

      // ── CHAPTER TITLE ─────────────────────────────────────────────────
      chapterTitle('CHAPTER 2'),
      chapterTitle('BACKGROUND AND LITERATURE REVIEW'),
      sp(),

      // ── 2.1 ───────────────────────────────────────────────────────────
      sec('2.1', 'Ransomware: Definition and Taxonomy'),
      sp(),
      subsec('2.1.1', 'Definition'),
      sp(),
      p('Ransomware is a category of malware that denies victims access to their own data or systems and demands payment, typically in cryptocurrency, for restoration. Unlike spyware or banking trojans that operate covertly over extended periods, ransomware is inherently disruptive: its damage becomes apparent within minutes to hours of execution, making early detection critical. The defining characteristic of modern ransomware is strong asymmetric encryption — commonly AES-256 for file content and RSA-2048 or higher for key encapsulation — which renders recovery without the attacker\'s private key computationally infeasible.'),
      sp(),
      subsec('2.1.2', 'Ransomware Execution Lifecycle'),
      sp(),
      p('A ransomware execution on Linux typically proceeds through four phases. In the reconnaissance phase, the process enumerates file system paths to identify victim files, typically targeting documents, databases, and virtual machine images. In the key generation phase, ephemeral encryption keys are generated and the public component is transmitted to the attacker\'s command-and-control server, or the session key is encrypted under a hardcoded public key. In the encryption phase, victim files are read, encrypted, and written back — either in place or to newly named files. In the extortion phase, ransom notes are deposited and the process terminates. The file I/O pattern of the encryption phase is the primary behavioral signal exploited by this work.'),
      sp(),
      subsec('2.1.3', 'Encryption Strategies and Evasion'),
      sp(),
      p('The choice of encryption strategy significantly affects the observable I/O signature. Table 2.1 summarizes the encryption strategies employed by the ten families studied in this work.'),
      sp(),

      // Table 2.1
      new Table({
        width: { size: CW, type: WidthType.DXA },
        columnWidths: [1400, 2000, 1600, 1400, 1962],
        rows: [
          new TableRow({ children: [
            hCell('Family', 1400), hCell('Strategy', 2000),
            hCell('Write Size', 1600), hCell('RENAME Rate', 1400), hCell('Evasion Characteristic', 1962),
          ]}),
          ...([
            ['Akira',      'Chunked partial', '4–64 KB variable', '~1%',   'Moderate I/O volume'],
            ['BlackBasta', 'Selective partial', 'Fixed 8,191 B',   '0.01%', 'Skips file header (67.3%); inverted class ratio'],
            ['Guunra',     'Full overwrite',   '4–128 KB',         '~2%',   'High benign I/O in mixed runs'],
            ['HelloKitty', 'Full overwrite',   '64–128 KB',        '~1%',   'ESXi-optimized; targets vmdk'],
            ['IceFire',    'Bulk sequential',  '128 KB fixed',     '7.32%', 'High RENAME; very large writes'],
            ['Lockbit',    'Interleaved',      '4–32 KB',          '14.09%','Highest RENAME rate; fastest encryption'],
            ['Monti',      'Chunked partial',  '4–64 KB',          '~2%',   'Lockbit-derived behavior'],
            ['Nitrogen',   'Variable partial', '1–64 KB',          '~1%',   'Loader; writes vary by payload'],
            ['RansomEXX',  'Full sequential',  '64–512 KB',        '~1%',   'High-throughput sequential I/O'],
            ['Sodinokibi', 'Partial file',     '4–32 KB',          '~2%',   'REvil variant; skips large files'],
          ].map(([f,s,w,r,e], i) => new TableRow({ children: [
            dCell(f,1400,false,i%2===1,true),
            dCell(s,2000,false,i%2===1),
            dCell(w,1600,true, i%2===1),
            dCell(r,1400,true, i%2===1),
            dCell(e,1962,false,i%2===1),
          ]}))),
        ],
      }),
      sp(),
      p('Table 2.1  Encryption strategies and behavioral characteristics of the ten ransomware families studied.', { noIndent: true, align: AlignmentType.CENTER, run: { italic: true, size: 22 } }),
      sp(),
      p('BlackBasta\'s selective encryption strategy is particularly noteworthy from a detection perspective. Unlike families that overwrite complete files, BlackBasta writes fixed 8,191-byte chunks to specific file offsets, deliberately skipping file headers. This produces a write-size distribution that is far narrower than that of any other family and a total I/O volume that may be lower than that of benign workloads in the same observation window. This thesis provides the first empirical confirmation of this behavior from raw eBPF I/O traces.'),
      sp(),

      // ── 2.2 ───────────────────────────────────────────────────────────
      sec('2.2', 'eBPF for Kernel-Level Security Monitoring'),
      sp(),
      subsec('2.2.1', 'Overview of eBPF'),
      sp(),
      p('The extended Berkeley Packet Filter (eBPF) is a subsystem of the Linux kernel that allows user-supplied programs to execute in a sandboxed in-kernel virtual machine with JIT compilation and formal safety verification. Originally designed for network packet filtering, eBPF has evolved into a general-purpose kernel instrumentation framework supporting tracepoints, kprobes, uprobes, and VFS hooks. Programs are written in a restricted subset of C, compiled to eBPF bytecode, and loaded via the bpf() syscall. The kernel\'s verifier statically checks all possible execution paths before accepting a program, guaranteeing termination and memory safety.'),
      sp(),
      subsec('2.2.2', 'VFS-Layer File System Monitoring'),
      sp(),
      p('For ransomware detection, the VFS layer provides the most semantically rich observation point. At the VFS layer, each file operation is associated with a dentry (directory entry) that resolves to an absolute file path, allowing the sensor to track per-file access patterns across processes. The sensor implemented in this work attaches kprobes to the vfs_read, vfs_write, vfs_open, vfs_rename, and vfs_unlink kernel functions, capturing the full context of each operation including PID, TGID, process name, file path, byte offset, and transfer size.'),
      sp(),
      p('BPF ring buffers (BPF_MAP_TYPE_RINGBUF) provide lock-free, multi-producer single-consumer data transfer between kernel and user space with minimal overhead. Measured overhead in idle conditions is below 0.5% CPU; under heavy ransomware I/O load it rises to approximately 2–4%, which is acceptable for production deployment.'),
      sp(),
      subsec('2.2.3', 'Advantages Over Alternative Monitoring Approaches'),
      sp(),
      p('Table 2.2 compares eBPF with alternative Linux file-system monitoring approaches across six criteria relevant to real-time ransomware detection.'),
      sp(),

      new Table({
        width: { size: CW, type: WidthType.DXA },
        columnWidths: [1600, 1200, 1200, 1200, 1200, 1162, 800],
        rows: [
          new TableRow({ children: [
            hCell('Approach',1600), hCell('Overhead',1200), hCell('Path Info',1200),
            hCell('Per-PID',1200),  hCell('Kernel Patch',1200), hCell('Offset/Size',1162), hCell('Latency',800),
          ]}),
          ...([
            ['eBPF (this work)', 'Very low', 'Yes', 'Yes', 'No',  'Yes', 'sub-ms'],
            ['auditd',          'Medium',   'Yes', 'Yes', 'No',  'No',  'ms'],
            ['inotify',         'Low',      'Dir only','Yes','No', 'No',  'ms'],
            ['fanotify',        'Low',      'Yes', 'Yes', 'No',  'No',  'ms'],
            ['Kernel module',   'Variable', 'Yes', 'Yes', 'Yes', 'Yes', 'sub-ms'],
            ['strace/ptrace',   'Very high','Yes', 'Yes', 'No',  'Yes', 'ms-s'],
          ].map(([a,o,p2,pid,kp,os,lat], i) => new TableRow({ children: [
            dCell(a,1600,false,i%2===1,i===0),
            dCell(o,1200,true, i%2===1),
            dCell(p2,1200,true,i%2===1),
            dCell(pid,1200,true,i%2===1),
            dCell(kp,1200,true,i%2===1),
            dCell(os,1162,true,i%2===1),
            dCell(lat,800,true,i%2===1),
          ]}))),
        ],
      }),
      sp(),
      p('Table 2.2  Comparison of Linux file-system monitoring approaches.', { noIndent: true, align: AlignmentType.CENTER, run: { italic: true, size: 22 } }),
      sp(),

      // ── 2.3 ───────────────────────────────────────────────────────────
      sec('2.3', 'Sequence Modeling with LSTM Networks'),
      sp(),
      subsec('2.3.1', 'Recurrent Neural Networks and the Vanishing Gradient Problem'),
      sp(),
      p('Recurrent Neural Networks (RNNs) process sequential data by maintaining a hidden state vector that is updated at each time step as a function of the current input and the previous state. While theoretically capable of capturing arbitrary-length dependencies, standard RNNs suffer from the vanishing gradient problem during backpropagation through time: gradients decay exponentially over long sequences, preventing the network from learning dependencies that span more than a few dozen steps. This limitation is particularly problematic for ransomware detection, where the discriminative signal may emerge only after hundreds or thousands of I/O events.'),
      sp(),
      subsec('2.3.2', 'Long Short-Term Memory (LSTM)'),
      sp(),
      p('The Long Short-Term Memory (LSTM) architecture addresses the vanishing gradient problem through a gating mechanism that explicitly controls information flow into and out of a cell state. The LSTM maintains two state vectors per layer: the hidden state h_t (short-term memory) and the cell state c_t (long-term memory). Three learned gates — forget, input, and output — determine what information is retained, added to, and read from the cell state at each step. Crucially, the cell state pathway creates a gradient highway that allows gradients to flow over hundreds of time steps without attenuation, enabling the detection of long-range behavioral patterns.'),
      sp(),
      subsec('2.3.3', 'Truncated Backpropagation Through Time (TBPTT)'),
      sp(),
      p('Training LSTM models on long sequences is memory-prohibitive because the full unrolled computation graph must be stored for backpropagation. Truncated Backpropagation Through Time (TBPTT) addresses this by dividing each sequence into fixed-size chunks and propagating gradients only within each chunk. The hidden state is preserved across chunk boundaries (carried forward without gradient flow), allowing the model to maintain temporal context across the full sequence while keeping the computation graph bounded. This allows the model to learn information about the entire sequence while keeping memory usage constant. In this work, a chunk size of 100 I/O events is used, balancing context preservation with training efficiency.'),
      sp(),

      // ── 2.4 ───────────────────────────────────────────────────────────
      sec('2.4', 'Machine Learning for Ransomware Detection'),
      sp(),
      subsec('2.4.1', 'Feature-Based Approaches'),
      sp(),
      p('Early machine learning approaches to ransomware detection relied on manually engineered features extracted from system call traces, file system events, or network traffic. Monika et al. (2016) demonstrated that a random forest classifier trained on file system metrics such as read/write ratios, file type distributions, and entropy values achieves high accuracy against known Windows ransomware families. Sgandurra et al. (2016) proposed EldeRan, which uses API call sequences and registry modifications as features for logistic regression classification. However, these approaches share a fundamental limitation: they require either fixed observation windows or static feature extraction that discards temporal ordering information.'),
      sp(),
      p('Storage-layer approaches such as RansomSave (Continella et al., 2016) and PayBreak (Kolodenker et al., 2017) operate at the block device level, using shadow copies or cryptographic key identification to enable recovery rather than prevention. While effective for Windows ransomware, these approaches cannot be directly applied to Linux environments without significant re-engineering.'),
      sp(),
      subsec('2.4.2', 'Deep Learning Approaches'),
      sp(),
      p('Deep learning methods have been applied to ransomware detection with the goal of learning behavioral representations automatically without manual feature engineering. Maniath et al. (2017) applied LSTM networks to API call sequences for Windows ransomware detection, achieving 96.7% accuracy on a limited dataset. More recently, the CLEAR framework (Bringoltz et al., 2025) introduced command-level annotation of NVMe I/O events and demonstrated that sequence models (including a micro-LSTM) trained on fine-grained event streams outperform aggregate feature approaches for both detection accuracy and detection latency. The CLEAR paper provides the conceptual foundation for the tokenization and evaluation methodology adopted in this thesis.'),
      sp(),
      p('RanSAP (Hirano and Hodges, 2022) and RanSMAP (Fujiki et al., 2025) introduce comprehensive datasets of ransomware storage access patterns on Linux, establishing that I/O-based behavioral signatures are both robust and measurable at the storage layer. These datasets confirm that Linux ransomware families exhibit distinct, learnable behavioral fingerprints accessible via kernel-level monitoring. The Minerva system (Morat et al., 2023) proposes file-based detection using entropy and access pattern features, but does not incorporate sequence modeling or eBPF-level monitoring.'),
      sp(),

      // ── 2.5 ───────────────────────────────────────────────────────────
      sec('2.5', 'Summary of Related Work'),
      sp(),
      p('Table 2.3 summarizes selected related detection systems along with their key characteristics. The comparison reveals three consistent gaps that motivate this thesis.'),
      sp(),

      new Table({
        width: { size: CW, type: WidthType.DXA },
        columnWidths: [1200, 700, 1000, 1100, 1100, 1100, 2162],
        rows: [
          new TableRow({ children: [
            hCell('System',1200), hCell('OS',700), hCell('Sensor',1000),
            hCell('ML Model',1100), hCell('Stateful',1100), hCell('Metrics',1100), hCell('Limitation',2162),
          ]}),
          ...([
            ['EldeRan (2016)',      'Win',  'API calls',   'LR / RF',    'No',  'Acc, F1',      'No temporal ordering; Windows only'],
            ['CLEAR (2025)',        'Win',  'NVMe cmds',   'uLSTM/RF',   'No',  'MDR, MBD3',    'Offline NVMe traces; Windows only'],
            ['RanSAP (2022)',       'Linux','Block I/O',   'Dataset only','N/A','N/A',          'No classifier; block-level only'],
            ['Minerva (2023)',      'Linux','VFS',         'RF + entropy','No', 'Acc, FPR',     'No sequence model; no LOFO'],
            ['RanSMAP (2025)',      'Linux','Block I/O',   'Dataset only','N/A','N/A',          'No classifier; block-level only'],
            ['This work (2026)',    'Linux','eBPF/VFS',    'Stateful uLSTM','Yes','MDR, MBD3',  'CPU training only; no fileless detection'],
          ].map(([s,o,sen,ml,st,met,lim], i) => new TableRow({ children: [
            dCell(s,1200,false,i%2===1,i===5),
            dCell(o,700,true, i%2===1),
            dCell(sen,1000,false,i%2===1),
            dCell(ml,1100,false,i%2===1),
            dCell(st,1100,true,i%2===1),
            dCell(met,1100,false,i%2===1),
            dCell(lim,2162,false,i%2===1),
          ]}))),
        ],
      }),
      sp(),
      p('Table 2.3  Comparison of selected ransomware detection systems.', { noIndent: true, align: AlignmentType.CENTER, run: { italic: true, size: 22 } }),
      sp(),

      // ── 2.6 ───────────────────────────────────────────────────────────
      sec('2.6', 'Research Gap and Positioning'),
      sp(),
      p('The literature review identifies three specific gaps that this thesis addresses. First, no published system combines eBPF-level VFS monitoring with stateful LSTM-based sequence classification on Linux. Existing eBPF security tools either produce aggregate statistics or operate at the block layer without file-path resolution. Second, no published study provides a rigorous LOFO evaluation of a sequence model trained on Linux ransomware I/O traces, making it impossible to assess genuine zero-day generalization capability. Third, the behavioral characteristics of evasive Linux ransomware families — particularly BlackBasta\'s selective encryption — have not been empirically characterized from raw kernel-level I/O traces. This thesis addresses all three gaps through the TRACE system, the ten-family LOFO evaluation, and the empirical BlackBasta analysis presented in Chapter 4.'),
      sp(),

      // ── 2.7 ───────────────────────────────────────────────────────────
      sec('2.7', 'Chapter Summary'),
      sp(),
      p('This chapter reviewed the theoretical foundations and related work underpinning this thesis. Section 2.1 established a taxonomy of ransomware encryption strategies, with particular attention to selective encryption as an evasion technique. Section 2.2 described the eBPF subsystem and its advantages for real-time VFS-layer monitoring, comparing it against alternative Linux monitoring approaches. Section 2.3 explained the LSTM architecture and TBPTT training methodology that underpin the Stage 1 classifier. Section 2.4 surveyed machine learning approaches to ransomware detection, identifying the progression from feature-based to sequence-based methods. Section 2.5 summarized and compared related detection systems, and Section 2.6 identified the research gaps addressed by this thesis. Chapter 3 presents the complete system methodology.'),
      sp(),

      new Paragraph({ children: [new PageBreak()] }),
    ],
  }],
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync('D:/MyProject/thesis/chapter2_background.docx', buf);
  console.log('Done: chapter2_background.docx (Mahidol template)');
});
