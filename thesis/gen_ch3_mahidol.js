// gen_ch3_mahidol.js -- Chapter 3: Methodology (Mahidol FOGS template)
// Generates chapter3_methodology.docx with TRACE system design,
// data collection, tokenization, model, training, evaluation, deployment.
// APA 7th citation format: (Author, Year)
'use strict';
const {
  Document, Packer, Paragraph, TextRun,
  Table, TableRow, TableCell,
  Header, Footer, AlignmentType, HeadingLevel,
  BorderStyle, WidthType, ShadingType,
  PageNumber, PageBreak, LevelFormat, ImageRun,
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

// -- Constants (Mahidol FOGS template) --
const TNR = 'Times New Roman';
const W   = 11906; const H = 16838;
const ML  = 2126;  const MR = 1418;
const MT  = 2126;  const MB = 1418;
const CW  = W - ML - MR;

// -- Helpers --
const { ieeeCaption, ieeeHCell, ieeeDCell, ieeeDCellLast, ieeeFootnote,
        bdrThick, bdrNone } = require('./ieee_table_helpers.js');
const allB = { top: { style: BorderStyle.SINGLE, size: 1, color: '000000' }, bottom: { style: BorderStyle.SINGLE, size: 1, color: '000000' }, left: bdrNone, right: bdrNone };
const cm   = { top: 60, bottom: 60, left: 100, right: 100 };

function p(text, opts = {}) {
  const runs = Array.isArray(text)
    ? text : [new TextRun({ text, font: TNR, size: 24, ...opts.run })];
  return new Paragraph({
    alignment: opts.align || AlignmentType.JUSTIFIED,
    spacing: { line: 360, lineRule: 'auto', before: 0, after: 0 },
    indent: opts.noIndent ? {} : { firstLine: 480 },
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
function sp() { return new Paragraph({ spacing: { line: 360, lineRule: 'auto' }, children: [] }); }
function bullet(text) {
  return new Paragraph({
    numbering: { reference: 'bullets', level: 0 },
    spacing: { line: 360, lineRule: 'auto' },
    children: [new TextRun({ text, font: TNR, size: 24 })],
  });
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
function dCell(text, w, center = false, alt = false, bold = false) { return ieeeDCell(text, w, center, bold); }
function makeHeader() {
  return new Header({
    children: [new Paragraph({
      alignment: AlignmentType.RIGHT,
      spacing: { line: 360, lineRule: 'auto' },
      children: [
        new TextRun({ text: 'Fac. of Grad. Studies, Mahidol Univ. M.Sc. (CSIT) / ', font: TNR, size: 22 }),
        new TextRun({ children: [PageNumber.CURRENT], font: TNR, size: 22 }),
      ],
    })],
  });
}

// =====================================================================
// DOCUMENT
// =====================================================================
const doc = new Document({
  numbering: { config: [{ reference: 'bullets', levels: [{ level: 0, format: LevelFormat.BULLET, text: '\u2022', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] }] },
  sections: [{
    properties: {
      page: { size: { width: W, height: H }, margin: { top: MT, bottom: MB, left: ML, right: MR } },
    },
    headers: { default: makeHeader() },
    children: [
      chapterTitle('Chapter 3'),
      chapterTitle('Methodology'),
      sp(),

      // ================================================================
      // 3.1 SYSTEM OVERVIEW
      // ================================================================
      sec('3.1', 'System Overview'),
      sp(),

      subsec('3.1.1', 'Design Goals and Requirements'),
      sp(),
      p('The TRACE system (Token-based Ransomware Analysis via Continuous eBPF) is designed to detect file-encrypting ransomware on Linux endpoints in real time. The system addresses six design requirements derived from the operational constraints of production deployment and the limitations identified in existing research (Bringoltz et al., 2025):'),
      sp(),
      bullet('Real-time detection: sub-second response time from first encryption event to alert, enabling intervention before significant data loss occurs.'),
      bullet('Low overhead: less than 5% average CPU utilisation on the monitored host, ensuring the monitoring system does not degrade production workloads.'),
      bullet('Zero-day generalisation: the ability to detect previously unseen ransomware families without model retraining, validated through Leave-One-Family-Out (LOFO) evaluation.'),
      bullet('Process-level granularity: classification operates at the individual process level, not at aggregate system level, enabling targeted quarantine of the offending process.'),
      bullet('No kernel patches required: the system uses eBPF with standard capabilities (CAP_BPF, CAP_PERFMON), avoiding the need for custom kernel modules or patches.'),
      bullet('Production deployability: the system packages as a systemd service with a web-based monitoring dashboard, installable via a single script.'),
      sp(),

      subsec('3.1.2', 'TRACE Architecture Overview'),
      sp(),
      p('TRACE implements an end-to-end pipeline from kernel-level event capture to real-time classification and incident response. The pipeline consists of five stages:'),
      sp(),
      bullet('Stage 1 (Kernel): eBPF kprobes attached to vfs_read, vfs_write, and vfs_rename capture I/O events at the Virtual File System (VFS) layer, emitting structured event records via a shared BPF ring buffer (BPF_RINGBUF_OUTPUT).'),
      bullet('Stage 2 (Userspace Tokenisation): A Python callback reconstructs file paths from the 7-level dentry walk, applies blacklist filtering, and converts each I/O event into two 10-bit tokens using a log-quantised encoding scheme identical to the CLEAR tokenisation (Bringoltz et al., 2025, Table 2).'),
      bullet('Stage 3 (Inference): A stateful micro-LSTM (uLSTM) with 182,849 parameters processes token chunks of 100 events, carrying hidden state across chunks to maintain temporal context across the entire process lifetime.'),
      bullet('Stage 4 (Detection): A 3-layer detection pipeline applies (a) a probability threshold, (b) a sustained-chunk consistency check, and (c) heuristic verification based on process reputation, binary path, and file path analysis.'),
      bullet('Stage 5 (Response): Upon confirmed detection, the system executes automatic quarantine (SIGSTOP), logs affected files with forensic categorisation, and optionally creates filesystem snapshots for recovery.'),
      sp(),
      p('The system extends the CLEAR framework (Bringoltz et al., 2025) -- originally demonstrated on Windows NVMe command streams collected offline via Xperf -- to the Linux operating system by replacing the NVMe-level data collection layer with a live eBPF sensor operating at the VFS layer. This adaptation addresses CLEAR Limitation #2: "the lack of data generated under the Linux OS" (Bringoltz et al., 2025, Section 7). Figure 3.1 illustrates the complete system architecture.'),
      sp(),
      caption('Figure 3.1  TRACE system architecture overview'),
      imgPara('fig3_2_system_architecture.png', 560, 400),
      sp(),

      subsec('3.1.3', 'Design Rationale: Why eBPF at the VFS Layer'),
      sp(),
      p('Three candidate instrumentation layers were considered for kernel-level I/O monitoring: the syscall interface, the Virtual File System (VFS) layer, and the block device layer. Table 3.1 compares their characteristics.'),
      sp(),
      ieeeCaption(1, 'Comparison of kernel I/O monitoring layers'),
      new Table({
        width: { size: CW, type: WidthType.DXA },
        columnWidths: [1800, 2200, 2200, 2162],
        rows: [
          new TableRow({ children: [
            hCell('Layer', 1800), hCell('Path Visibility', 2200),
            hCell('PID Attribution', 2200), hCell('Overhead', 2162),
          ]}),
          new TableRow({ children: [
            dCell('Syscall', 1800, false, false, true), dCell('Full path', 2200),
            dCell('Direct', 2200), dCell('High (every syscall)', 2162),
          ]}),
          new TableRow({ children: [
            dCell('VFS (selected)', 1800, false, true, true), dCell('Full path via dentry', 2200, false, true),
            dCell('Direct', 2200, false, true), dCell('Moderate (file ops only)', 2162, false, true),
          ]}),
          new TableRow({ children: [
            dCell('Block device', 1800), dCell('None (sector only)', 2200),
            dCell('Requires BPF map join', 2200), dCell('Low', 2162),
          ]}),
        ],
      }),
      sp(),
      p('The VFS layer was selected because it provides both full file path visibility (via dentry traversal) and direct process attribution (via bpf_get_current_pid_tgid), while incurring moderate overhead by firing probes only on file operations rather than on every system call. The block device layer, while lower overhead, lacks path and PID information without additional BPF map infrastructure to join inode-to-path mappings -- a complexity that the CLEAR paper itself acknowledges as "computationally expensive" even for offline processing (Bringoltz et al., 2025, Section 4).'),
      sp(),
      p('The decision to omit exact byte-range overlap computation (Write-after-Read, Read-after-Read) in the eBPF sensor is supported by four converging lines of evidence. First, the CLEAR paper explicitly states that these derived attributes are "computationally expensive to generate" (Bringoltz et al., 2025, p.3). Second, CLEAR precomputes them offline using cuckoo hash tables and causal databases -- infrastructure incompatible with live kernel-path monitoring. Third, the CLEAR feature ablation study (Table 4, p.9) identifies auxiliary features (WaR/RaR/WaW) as the weakest feature group (x1.3 MDR degradation when removed), while the primary signal -- offset (x2.1) and delta_t (x1.7) -- is fully captured by the TRACE tokeniser. Fourth, empirical validation on the TRACE dataset confirmed that the sequential WaR approximation produces zero variance across 18,135 processes, carrying no discriminative signal.'),
      sp(),

      subsec('3.1.4', 'Threat Model and Assumptions'),
      sp(),
      p('TRACE targets Linux file-encrypting ransomware that generates observable I/O patterns at the VFS layer. The threat model assumes that the ransomware performs a sequence of READ (to obtain plaintext), WRITE (to overwrite with ciphertext), and optionally RENAME (to change the file extension) operations on victim files. This pattern encompasses the dominant ransomware families observed in the wild, including full-file encryption (HelloKitty, Lockbit), selective partial encryption (BlackBasta, Akira), and metadata-appending variants (Sodinokibi, Monti).'),
      sp(),
      p('The following are explicitly out of scope: kernel-level rootkits that disable eBPF probes, fileless malware operating entirely in memory, pure data exfiltration without on-disk encryption, and ransom note droppers that do not encrypt files (e.g., the Trigona variant tested in Section 4). The eBPF sensor is assumed to be protected against tampering via the Linux immutable attribute (chattr +i) applied to the sensor binary and log directory.'),
      sp(),

      // ================================================================
      // 3.2 DATA COLLECTION INFRASTRUCTURE
      // ================================================================
      sec('3.2', 'Data Collection Infrastructure'),
      sp(),

      subsec('3.2.1', 'Isolated Virtual Machine Environment'),
      sp(),
      p('All data collection was performed in an isolated virtual machine to prevent ransomware escape to the host system. The VM was configured as follows: Oracle VirtualBox hypervisor, Ubuntu 22.04 LTS guest with kernel 6.17.0-14-generic, 14 allocated CPU cores, 8 GB RAM, and NAT networking. A secondary 512 GB NVMe SSD was mounted at /media/nattatiya/512GB as the victim file storage disk.'),
      sp(),
      p('Victim files were organised into five sets (Set1 through Set5), each containing files from three sources: the NapierOne standard ransomware research corpus (Davies et al., 2022), images from the DiffusionDB dataset (Wang et al., 2022), and Python-generated synthetic files with controlled entropy profiles. Table 3.2 summarises the victim file sets.'),
      sp(),
      ieeeCaption(2, 'Victim file sets used for data collection'),
      new Table({
        width: { size: CW, type: WidthType.DXA },
        columnWidths: [1400, 1800, 1800, 1800, 1562],
        rows: [
          new TableRow({ children: [
            hCell('Set', 1400), hCell('Size (GB)', 1800), hCell('Files', 1800),
            hCell('Avg File Size', 1800), hCell('Sources', 1562),
          ]}),
          new TableRow({ children: [
            dCell('Set1', 1400, true), dCell('29', 1800, true), dCell('20,129', 1800, true),
            dCell('1.4 MB', 1800, true), dCell('NapierOne + Synthetic', 1562),
          ]}),
          new TableRow({ children: [
            dCell('Set2', 1400, true, true), dCell('172', 1800, true, true), dCell('117,139', 1800, true, true),
            dCell('1.5 MB', 1800, true, true), dCell('NapierOne + DiffusionDB', 1562, false, true),
          ]}),
          new TableRow({ children: [
            dCell('Set3', 1400, true), dCell('164', 1800, true), dCell('155,101', 1800, true),
            dCell('1.1 MB', 1800, true), dCell('NapierOne + DiffusionDB', 1562),
          ]}),
          new TableRow({ children: [
            dCell('Set4', 1400, true, true), dCell('73', 1800, true, true), dCell('170,170', 1800, true, true),
            dCell('430 KB', 1800, true, true), dCell('DiffusionDB', 1562, false, true),
          ]}),
          new TableRow({ children: [
            dCell('Set5', 1400, true), dCell('30', 1800, true), dCell('70,314', 1800, true),
            dCell('430 KB', 1800, true), dCell('DiffusionDB + Synthetic', 1562),
          ]}),
        ],
      }),
      sp(),
      p('Before each data collection run, the VM was restored to a clean snapshot (clear_state1) using VBoxManage, ensuring that (a) no residual encrypted files contaminated subsequent runs, and (b) the system state was identical across all experiments.'),
      sp(),

      subsec('3.2.2', 'eBPF Sensor Design'),
      sp(),
      p('The data collection sensor (sensor_full.py) uses the BCC (BPF Compiler Collection) framework to attach three kernel probes (kprobes) at the VFS layer:'),
      sp(),
      bullet('vfs_read: captures file read operations (opcode = 2), recording the file offset, size, and path.'),
      bullet('vfs_write: captures file write operations (opcode = 1), recording the same fields plus the process identity.'),
      bullet('vfs_rename: captures file rename operations (opcode = 5), recording both the old and new file names.'),
      sp(),
      p('Notably, vfs_open, filp_close, and vfs_unlink are not probed. This design decision reduces sensor overhead but limits the tokenisation to three opcodes, a constraint documented as a known limitation in Section 5.3.'),
      sp(),
      p('Each captured event is stored in a per-CPU array buffer (BPF_PERCPU_ARRAY) to comply with the eBPF 512-byte stack limit, then transmitted to userspace via a shared ring buffer (BPF_RINGBUF_OUTPUT) configured at 32 MB. Unlike per-CPU perf buffers, the ring buffer is shared across all CPU cores, eliminating event loss caused by per-CPU buffer imbalance under high I/O load. A BPF-side per-CPU drop counter tracks any events discarded when the ring buffer is full, enabling accurate overflow monitoring without callback overhead. File paths are reconstructed by traversing the dentry hierarchy up to 7 levels, with each level stored in a separate field (d0 through d6) and reassembled in the Python callback.'),
      sp(),
      p('The sensor implements two anti-tampering measures. First, the sensor binary and its parent directory are marked immutable via chattr +i, preventing ransomware from deleting or encrypting the monitoring process. Second, the log directory (/var/log/sensor_logs/) is marked as append-only via chattr +a, ensuring that existing log data cannot be overwritten even if the ransomware gains root privileges.'),
      sp(),

      subsec('3.2.3', 'Automated Orchestration Pipeline'),
      sp(),
      p('The data collection process was automated using a Python-based orchestrator (orchestrator_malware_final.py) that manages the complete lifecycle of each experiment run through six phases:'),
      sp(),
      bullet('Phase 1 (Environment Preparation): The orchestrator restores the VM snapshot via VBoxManage, boots the VM in headless mode, and establishes an SSH connection using Paramiko with up to 20 retry attempts.'),
      bullet('Phase 2 (Sensor Launch): The eBPF sensor is started via nohup with output redirected to /var/log/sensor_logs/raw_data.bin. The orchestrator verifies successful launch by checking pgrep.'),
      bullet('Phase 3 (Malware Execution): The malware binary is extracted from an encrypted ZIP archive (7z, password: infected), permissions are set (chmod 777), and the binary is executed using a family-specific command template from malware_profiles.json.'),
      bullet('Phase 4 (Collection Loop): The orchestrator polls every 10 seconds for 600 seconds (10 minutes), monitoring event count growth, malware PID status, and CPU utilisation. Early termination occurs if the malware dies and no new events are generated for 60 seconds.'),
      bullet('Phase 5 (Cleanup and Retrieval): All processes (malware, benign simulator, sensor) are terminated via SIGINT for graceful shutdown. The raw CSV log is retrieved via SFTP and parsed into Parquet format with event-level labeling.'),
      bullet('Phase 6 (Quality Gate): Runs with fewer than 50 malware events are voided and retried, up to a maximum of 2 retries per round.'),
      sp(),
      p('Notifications for run completion, failure, and quality gate violations are sent to Discord and LINE messaging services via webhook integration.'),
      sp(),
      caption('Figure 3.2  Automated data collection infrastructure'),
      imgPara('data_collection_diagram.png', 560, 420),
      sp(),

      subsec('3.2.4', 'CSV-to-Parquet Conversion and Labeling'),
      sp(),
      p('The raw CSV sensor output is converted to Apache Parquet format through a multi-step pipeline. The CSV is parsed using Pandas with C-engine acceleration and fallback to the Python engine for malformed rows. Numeric columns (PID, PPID, Offset, Size) are cast to Int32/Int64 types with nullable support for memory efficiency.'),
      sp(),
      p('Event-level labeling assigns Label = 1 to events where the Process Name matches the malware binary hash (first 12 characters) or the family name. This name-based approach was adopted after discovering that the original PID-based labeling propagated labels incorrectly to system processes (dpkg, snap, uname) that shared a process tree with the malware launcher. The labeling fix reduced the apparent Sodinokibi MDR from 45.16% to 0.0% by removing 204 mislabeled system processes from the malware set. Each run produces three output files: recording.parquet (16 columns of I/O events), process_tree.parquet (process hierarchy with PPID lineage), and recording_metadata.json (run metadata including family, SHA-256 hash, event counts, and duration).'),
      sp(),

      // ================================================================
      // 3.3 DATASET
      // ================================================================
      sec('3.3', 'Dataset'),
      sp(),

      subsec('3.3.1', 'Ransomware Families'),
      sp(),
      p('The dataset comprises 10 Linux ransomware families representing diverse encryption strategies and I/O behavioural patterns. Table 3.3 summarises the key characteristics of each family.'),
      sp(),
      ieeeCaption(3, 'Ransomware family characteristics'),
      new Table({
        width: { size: CW, type: WidthType.DXA },
        columnWidths: [1400, 2000, 1500, 1500, 1962],
        rows: [
          new TableRow({ children: [
            hCell('Family', 1400), hCell('Encryption Strategy', 2000),
            hCell('RENAME %', 1500), hCell('Runs', 1500), hCell('Pattern', 1962),
          ]}),
          new TableRow({ children: [
            dCell('Akira', 1400), dCell('Full-file', 2000), dCell('6.1%', 1500, true), dCell('44', 1500, true), dCell('WRITE-WRITE dominant', 1962),
          ]}),
          new TableRow({ children: [
            dCell('BlackBasta', 1400, false, true, true), dCell('Selective (8,191 B)', 2000, false, true), dCell('0.03%', 1500, true, true), dCell('37', 1500, true, true), dCell('READ-WRITE alternating', 1962, false, true),
          ]}),
          new TableRow({ children: [
            dCell('Guunra', 1400), dCell('Rename-only', 2000), dCell('100%', 1500, true), dCell('21', 1500, true), dCell('RENAME-RENAME', 1962),
          ]}),
          new TableRow({ children: [
            dCell('HelloKitty', 1400, false, true), dCell('Full-file + metadata', 2000, false, true), dCell('10.0%', 1500, true, true), dCell('38', 1500, true, true), dCell('W-W-R-W-RENAME cycle', 1962, false, true),
          ]}),
          new TableRow({ children: [
            dCell('IceFire', 1400), dCell('Full-file', 2000), dCell('7.7%', 1500, true), dCell('33', 1500, true), dCell('READ-heavy', 1962),
          ]}),
          new TableRow({ children: [
            dCell('Lockbit', 1400, false, true), dCell('Full-file', 2000, false, true), dCell('14.2%', 1500, true, true), dCell('39', 1500, true, true), dCell('Most diverse opcode mix', 1962, false, true),
          ]}),
          new TableRow({ children: [
            dCell('Monti', 1400), dCell('Full-file', 2000), dCell('22.9%', 1500, true), dCell('22', 1500, true), dCell('R/W/RENAME cycle', 1962),
          ]}),
          new TableRow({ children: [
            dCell('Nitrogen', 1400, false, true), dCell('Full-file', 2000, false, true), dCell('5.9%', 1500, true, true), dCell('33', 1500, true, true), dCell('Most benign-like', 1962, false, true),
          ]}),
          new TableRow({ children: [
            dCell('RansomEXX', 1400), dCell('Full-file', 2000), dCell('15.4%', 1500, true), dCell('31', 1500, true), dCell('Mixed', 1962),
          ]}),
          new TableRow({ children: [
            dCell('Sodinokibi', 1400, false, true), dCell('Full-file + trailer', 2000, false, true), dCell('6.8%', 1500, true, true), dCell('22', 1500, true, true), dCell('Single-process', 1962, false, true),
          ]}),
        ],
      }),
      sp(),
      p('BlackBasta was selected as the LOFO held-out family because it employs the most evasive encryption strategy: fixed 8,191-byte partial writes that skip the file header, combined with a near-zero RENAME rate (0.03%). This combination makes BlackBasta the hardest family to distinguish from benign I/O patterns, providing the most rigorous test of zero-day generalisation.'),
      sp(),

      subsec('3.3.2', 'Dataset Composition'),
      sp(),
      p('The final dataset comprises 508 usable Parquet files: 164 ransomware-only runs, 156 mixed runs (ransomware executing concurrently with benign workload simulation), and 188 standalone benign recordings. The dataset spans 320 run directories across 10 ransomware families, containing a total of 744.6 million I/O events and 341 malware processes. Five victim file sets (Set1 through Set5) were rotated across runs to ensure diversity in file types and sizes.'),
      sp(),

      subsec('3.3.3', 'Labeling Methodology'),
      sp(),
      p('Event-level labeling assigns Label = 1 only to events where the Process Name matches the malware binary hash (first 12 characters) or the family name. This name-based approach was developed after discovering that the original PID-based labeling incorrectly propagated malware labels to system processes (dpkg, snap, uname, dirname) that appeared in the malware process tree due to exec() inheritance. The relabeling was implemented via relabel_mislabeled.py and applied to all 10 families.'),
      sp(),
      p('One notable case is HelloKitty, which forks a 16-event launcher stub process alongside its main encryption process. Both processes share the same binary name (malware hash), so both are correctly labeled as malware. However, the stub process performs only library initialisation and log writing -- zero writes to victim files -- making it too short for reliable LSTM classification. This is documented as a known limitation rather than a labeling error.'),
      sp(),

      subsec('3.3.4', 'Data Quality Audit'),
      sp(),
      p('A comprehensive data quality audit (validate_merged_dataset.py) verified all 320 run directories against five criteria: (1) schema consistency -- all 16 required columns present, (2) label correctness -- only values 0 and 1 with no contamination, (3) no null or NaN values in key columns (Timestamp, OpCode, Size, Label), (4) no negative values in Size or Offset, and (5) valid OpCode values restricted to {1, 2, 5}. All 320 runs passed with zero errors and zero warnings. Two runs were quarantined prior to the audit: RUN_IceFire_Set1_182048 (zero victim file hits) and RUN_MIXED_Mirai_Set1_102810 (Mirai is a botnet, not ransomware).'),
      sp(),

      subsec('3.3.5', 'Class Imbalance'),
      sp(),
      p('The dataset exhibits extreme class imbalance at the process level: approximately 992,714 benign processes versus 341 malware processes (2,910:1 ratio). At the event level, the imbalance is mild: 422.6 million malware events versus 322.0 million benign events (1.3:1). Approximately 57.8% of all processes have fewer than 10 events and are skipped during training (MIN_EVENTS threshold). Three mitigation strategies are employed: (1) BCEWithLogitsLoss with pos_weight capped at 10.0 to prevent false-positive explosion, (2) MAX_BENIGN_PROCS = 5,000 to limit benign process count in training, and (3) stratified data splitting to ensure all families are represented in both training and validation sets.'),
      sp(),

      // ================================================================
      // 3.4 TOKENIZATION
      // ================================================================
      sec('3.4', 'Tokenization Scheme'),
      sp(),

      subsec('3.4.1', '10-bit Token Layout'),
      sp(),
      p('Each I/O event is encoded into two 10-bit tokens (VOCAB_SIZE = 1,024), following the tokenisation scheme of the CLEAR framework (Bringoltz et al., 2025, Table 2). Token1 encodes temporal, size, and opcode information; Token2 encodes spatial position and behavioural auxiliary features. Table 3.4 defines each field.'),
      sp(),
      ieeeCaption(4, '10-bit token field definitions'),
      new Table({
        width: { size: CW, type: WidthType.DXA },
        columnWidths: [1200, 1400, 1400, 4362],
        rows: [
          new TableRow({ children: [
            hCell('Token', 1200), hCell('Field', 1400), hCell('Bits', 1400), hCell('Encoding', 4362),
          ]}),
          new TableRow({ children: [
            dCell('Token1', 1200, true), dCell('index', 1400), dCell('1', 1400, true), dCell('Always 0 (identifies Token1)', 4362),
          ]}),
          new TableRow({ children: [
            dCell('', 1200, false, true), dCell('delta_t', 1400, false, true), dCell('4', 1400, true, true), dCell('floor(log2(ms + 1)), clamped [0, 15]', 4362, false, true),
          ]}),
          new TableRow({ children: [
            dCell('', 1200), dCell('size_q', 1400), dCell('4', 1400, true), dCell('floor(log2(bytes + 1)), clamped [0, 15]', 4362),
          ]}),
          new TableRow({ children: [
            dCell('', 1200, false, true), dCell('opcode_q', 1400, false, true), dCell('1', 1400, true, true), dCell('min(opcode, 1): READ=0, WRITE/RENAME=1', 4362, false, true),
          ]}),
          new TableRow({ children: [
            dCell('Token2', 1200, true), dCell('index', 1400), dCell('1', 1400, true), dCell('Always 1 (identifies Token2)', 4362),
          ]}),
          new TableRow({ children: [
            dCell('', 1200, false, true), dCell('offset_msb', 1400, false, true), dCell('4', 1400, true, true), dCell('(offset / 4096) >> 2, masked to 4 bits', 4362, false, true),
          ]}),
          new TableRow({ children: [
            dCell('', 1200), dCell('offset_lsb', 1400), dCell('2', 1400, true), dCell('(offset / 4096) & 0x3', 4362),
          ]}),
          new TableRow({ children: [
            dCell('', 1200, false, true), dCell('aux', 1400, false, true), dCell('3', 1400, true, true), dCell('bit2=RENAME, bit1=WaR, bit0=RaR', 4362, false, true),
          ]}),
        ],
      }),
      sp(),
      p('The temporal fields (delta_t, size_q) use log-quantisation to compress the wide dynamic range of I/O timing and sizes into 4-bit values. The file offset is first converted to 4,096-byte page units, then split into two sub-fields using standard bit manipulation: the upper 4 bits (offset_msb = pages >> 2) capture coarse file position, while the lower 2 bits (offset_lsb = pages & 0x3) capture fine-grained page alignment. Together, the 6-bit offset field can represent 64 distinct page regions within a file. The auxiliary bits encode sequential opcode transitions: WaR fires when a WRITE immediately follows a READ to the same process, and RaR fires on consecutive READ events, providing behavioural signals characteristic of encrypt-in-place ransomware patterns.'),
      sp(),

      caption('Figure 3.3  10-bit tokenization layout with example calculation'),
      imgPara('trace_10bit_tokenization_layout.drawio.png', 520, 450),
      sp(),

      subsec('3.4.2', 'Effective Signal Analysis'),
      sp(),
      p('The tokeniser remaps sensor opcodes to the model encoding (READ=0, WRITE=1) before quantisation. All 20 bits across two tokens carry useful signal: delta_t (4 bits, I/O velocity), size_q (4 bits, write size patterns), opcode_q (1 bit, read vs write), offset (6 bits, spatial file position), RENAME (1 bit, rename behaviour), WaR (1 bit, write-after-read pattern), and RaR (1 bit, read-after-read pattern), plus 2 index bits identifying Token1 vs Token2. This is consistent with the CLEAR ablation study (Bringoltz et al., 2025, Table 4), which identifies offset (x2.1 MDR degradation) and delta_t (x1.7) as the primary detection signals, with auxiliary features (WaR/RaR/WaW) contributing a smaller but non-negligible x1.3 factor.'),
      sp(),

      // ================================================================
      // 3.5 MODEL ARCHITECTURE
      // ================================================================
      sec('3.5', 'Model Architecture'),
      sp(),

      subsec('3.5.1', 'Stateful Micro-LSTM'),
      sp(),
      p('The TRACE detection model is a stateful micro-LSTM (uLSTM) comprising five layers: an embedding layer (1,024 x 128), a single-layer LSTM (128 x 64), a dropout layer (p = 0.3), and two fully connected layers (64 x 32 with ReLU activation, followed by 32 x 1). The total parameter count is 182,849, making the model suitable for CPU-based inference on resource-constrained endpoints. The model processes one process at a time (batch_size = 1), with the LSTM hidden state (h, c) carried across sequential chunks to maintain temporal context over the entire process lifetime.'),
      sp(),

      subsec('3.5.2', 'Truncated Backpropagation Through Time'),
      sp(),
      p('Training employs Truncated Backpropagation Through Time (TBPTT) with a chunk size of 100 events (200 tokens). Per-process gradient accumulation divides the loss by the number of chunks before calling optimizer.step(), ensuring that every process contributes equal gradient magnitude regardless of its I/O length. The hidden state is detached between chunks (hidden = (h.detach(), c.detach())) to prevent gradient flow across chunk boundaries. All training is performed in float32 precision; BF16 mixed-precision was disabled after observing NaN values in the LSTM hidden state caused by the 8-bit mantissa of BF16.'),
      sp(),

      subsec('3.5.3', 'Hyperparameters'),
      sp(),
      p('Table V summarises the model hyperparameters used for all experiments reported in this thesis. The values follow the CLEAR defaults where applicable, with adjustments for the T4 GPU memory budget and the 10-bit vocabulary size.'),
      sp(),
      ieeeCaption(5, 'Model hyperparameters'),
      new Table({
        width: { size: CW, type: WidthType.DXA },
        columnWidths: [3500, 2000, 2862],
        rows: [
          new TableRow({ children: [
            hCell('Parameter', 3500), hCell('Value', 2000), hCell('Rationale', 2862),
          ]}),
          new TableRow({ children: [
            dCell('VOCAB_SIZE', 3500), dCell('1,024', 2000, true), dCell('2^10 (10-bit tokens)', 2862),
          ]}),
          new TableRow({ children: [
            dCell('EMBED_DIM', 3500, false, true), dCell('128', 2000, true, true), dCell('CLEAR default', 2862, false, true),
          ]}),
          new TableRow({ children: [
            dCell('HIDDEN_SIZE', 3500), dCell('64', 2000, true), dCell('CLEAR default', 2862),
          ]}),
          new TableRow({ children: [
            dCell('CHUNK_SIZE', 3500, false, true), dCell('200 tokens (100 events)', 2000, true, true), dCell('T4 memory budget', 2862, false, true),
          ]}),
          new TableRow({ children: [
            dCell('LEARNING_RATE', 3500), dCell('0.001', 2000, true), dCell('Adam default', 2862),
          ]}),
          new TableRow({ children: [
            dCell('DROPOUT', 3500, false, true), dCell('0.3', 2000, true, true), dCell('Regularisation', 2862, false, true),
          ]}),
          new TableRow({ children: [
            dCell('GRAD_CLIP', 3500), dCell('1.0', 2000, true), dCell('Prevent exploding gradients', 2862),
          ]}),
          new TableRow({ children: [
            dCell('EPOCHS', 3500, false, true), dCell('10 (early stop)', 2000, true, true), dCell('Patience = 3', 2862, false, true),
          ]}),
          new TableRow({ children: [
            dCell('pos_weight', 3500), dCell('min(ratio/2, 10.0)', 2000, true), dCell('Capped to prevent FP explosion', 2862),
          ]}),
          new TableRow({ children: [
            dCell('DECISION_THRESHOLD', 3500, false, true), dCell('0.30 / 0.85', 2000, true, true), dCell('Eval / real-time standalone', 2862, false, true),
          ]}),
        ],
      }),
      sp(),

      // ================================================================
      // 3.6 TRAINING METHODOLOGY
      // ================================================================
      sec('3.6', 'Training Methodology'),
      sp(),

      subsec('3.6.1', 'Leave-One-Family-Out Protocol'),
      sp(),
      p('The primary evaluation protocol holds out BlackBasta entirely from training, simulating a zero-day scenario in which the detection system encounters a novel ransomware family with no prior training examples. BlackBasta was selected because its selective encryption strategy (fixed 8,191-byte writes, header skipping, near-zero RENAME rate) represents the most challenging evasion case among the 10 families. All 9 remaining families are used for training; 100% of BlackBasta data is reserved for held-out testing.'),
      sp(),

      subsec('3.6.2', '3-Way Data Split'),
      sp(),
      p('A proper 3-way split was implemented to eliminate test-set leakage in model selection. A preliminary 2-way split (using the held-out BlackBasta test set for early stopping) was identified as a source of optimistic bias and corrected. The final split is:'),
      sp(),
      bullet('Training set: 70% of benign files + 80% of known malware files (stratified per family).'),
      bullet('Validation set: 10% of benign files + 20% of known malware files (stratified per family). Used exclusively for early stopping and learning rate scheduling.'),
      bullet('Test set: 20% of benign files + 100% of BlackBasta. Never used during training or model selection.'),
      sp(),
      p('Known malware is split using sklearn train_test_split with stratification per family, ensuring that every family is represented in both training and validation sets. Benign files are split 70/10/20 using a fixed random seed (random_state = 42) for reproducibility.'),
      sp(),

      subsec('3.6.3', 'Loss Function and Class Weighting'),
      sp(),
      p('The model is trained with BCEWithLogitsLoss (binary cross-entropy with logits). The positive class weight is set to min(max(1.0, ratio/2.0), 10.0), where ratio is the benign-to-malware process count ratio. Capping at 10.0 was found necessary after preliminary experiments showed that uncapped weights caused false-positive explosion. Per-process gradient accumulation normalises the loss by the number of chunks, ensuring equal gradient contribution regardless of process length.'),
      sp(),

      subsec('3.6.4', 'Early Stopping and Learning Rate Schedule'),
      sp(),
      p('ReduceLROnPlateau monitors validation loss with patience = 1 and halves the learning rate (factor = 0.5) when no improvement is observed. Early stopping with patience = 3 terminates training when three consecutive epochs fail to improve validation loss. The best model checkpoint (lowest validation loss) is saved with the full state dictionary, optimizer state, validation loss, and configuration. Validation loss is monitored on the dedicated validation set, not the held-out test set, eliminating the data leakage present in the preliminary setup.'),
      sp(),

      // ================================================================
      // 3.7 EVALUATION METHODOLOGY
      // ================================================================
      sec('3.7', 'Evaluation Methodology'),
      sp(),

      subsec('3.7.1', 'Primary Metrics'),
      sp(),
      p('The primary evaluation metric is the Missed Detection Rate (MDR), defined as MDR = FN / (TP + FN) x 100%, where FN is the number of malware processes not detected and TP is the number detected. Two MDR variants are reported:'),
      sp(),
      bullet('Streaming MDR: a process is considered detected if the model probability exceeds the threshold at any chunk during its event stream. This reflects real-time deployment behaviour.'),
      bullet('Per-run MDR: an attack run is considered detected if at least one malware process in the run is detected. This metric is more operationally relevant, as detecting any process in a ransomware attack is sufficient to trigger quarantine.'),
      sp(),
      p('The secondary metric MBD3 (Median Bytes to Detection, P75 percentile) quantifies how many bytes a ransomware process writes before the first detection alert, serving as a proxy for data loss exposure. Lower MBD3 values indicate earlier detection and less data loss.'),
      sp(),
      p('Note: TRACE MDR is measured per-process, while the CLEAR paper measures MDR per-traffic-volume at a fixed false alarm rate. Direct numerical comparison between the two metrics is not appropriate.'),
      sp(),

      subsec('3.7.2', 'Per-Family Evaluation'),
      sp(),
      p('The retrained model is evaluated on all 10 families individually using kaggle_eval_all_families.py. For each family, the evaluation loads up to 2,000 benign processes alongside all malware processes from that family, computes both streaming and batch metrics, and reports per-PID and per-run MDR, MBD3, AUC, and confusion matrix components.'),
      sp(),

      subsec('3.7.3', 'Out-of-Distribution 3-Group Protocol'),
      sp(),
      p('To assess generalisation to unseen ransomware families, TRACE implements the OOD evaluation protocol from CLEAR Section 6 (Bringoltz et al., 2025). The 10 families are divided into 3 roughly equal groups:'),
      sp(),
      bullet('G1: Akira, BlackBasta, Guunra, HelloKitty (4 families)'),
      bullet('G2: IceFire, Lockbit, Monti (3 families)'),
      bullet('G3: Nitrogen, RansomEXX, Sodinokibi (3 families)'),
      sp(),
      p('For each of 3 runs, the model is trained on 2 groups (malware files split 50/50 into train and ID test) and evaluated on the remaining group as OOD test. Benign files are split 80/20 and held constant across all runs. The grouping follows an equal-size strategy rather than behavioural clustering, as the CLEAR paper uses TLSH similarity clustering over 47 families -- a technique not applicable to a 10-family dataset where each family is already distinct. The average across 3 runs provides a robust estimate of zero-day generalisation.'),
      sp(),

      subsec('3.7.4', 'Cross-Machine Validation'),
      sp(),
      p('An independent validation set of 14 runs was collected from a separate physical machine with different hardware characteristics (CPU, disk speed, background processes). These runs span 3 families: BlackBasta (5 runs), HelloKitty (5 runs), and Sodinokibi (4 runs). None of the cross-machine runs were used in training, validation, or primary evaluation, providing a pure test of environmental generalisation.'),
      sp(),

      // ================================================================
      // 3.8 REAL-TIME DEPLOYMENT ARCHITECTURE
      // ================================================================
      sec('3.8', 'Real-Time Deployment Architecture'),
      sp(),

      subsec('3.8.1', 'System Design'),
      sp(),
      p('The real-time deployment prototype implements the complete TRACE pipeline as a single Python process with four threads: (1) the main thread runs the eBPF ring_buffer_poll loop, copying each event into a memory queue for rapid buffer consumption, (2) an inference worker thread dequeues events, performs tokenisation, and runs PyTorch uLSTM inference, (3) a Flask daemon thread serves the web dashboard and REST API, and (4) a broadcaster thread pushes state snapshots to connected WebSocket clients at 1 Hz. Separating the ring buffer consumer (thread 1) from the inference worker (thread 2) ensures that the ring buffer is drained at kernel speed without being blocked by PyTorch forward-pass latency, eliminating buffer overflow even under sustained backup workloads such as Timeshift rsync. The shared BPF ring buffer is configured at 32 MB.'),
      sp(),
      p('Each monitored process is tracked through a per-PID state object (PIDState) that maintains the token buffer, LSTM hidden state (h, c), I/O counters, and detection status. Two mechanisms ensure correct state lifecycle management. First, a sched_process_exit tracepoint in the eBPF program emits a sentinel event (opcode = 255) when any process terminates, which triggers immediate removal of the corresponding PIDState in userspace. This prevents memory leaks from accumulating state for terminated processes, and avoids incorrect inference caused by PID reuse -- a common behaviour in Linux where the kernel recycles PID numbers, potentially causing a new benign process to inherit the LSTM hidden state of a previously terminated ransomware process. Second, a periodic cleanup sweep (every 30 seconds) removes PIDState entries for processes that no longer exist in /proc, serving as a fallback for cases where the exit tracepoint event is lost due to ring buffer overflow. Figure 3.4 illustrates the PIDState structure and lifecycle.'),
      sp(),
      caption('Figure 3.4  Per-PID state structure and lifecycle'),
      imgPara('trace_per_pid_state_lifecycle.drawio.png', 520, 500),
      sp(),

      subsec('3.8.2', '3-Layer Detection Pipeline'),
      sp(),
      p('To maintain high recall while reducing false positives from benign write-heavy workloads in real-time deployment, a 3-layer detection pipeline was developed:'),
      sp(),
      bullet('Layer 1 (Model Probability): The uLSTM probability must exceed 0.85 for the current chunk. This threshold was empirically validated: benign bulk file copy (cp -r) produces prob = 0.734 (below threshold), while ransomware produces prob > 0.98.'),
      bullet('Layer 2 (Sustained Consistency): The probability must exceed the threshold for 3 consecutive chunks (300 events), filtering transient spikes from short-lived system processes such as dpkg-deb or depmod.'),
      bullet('Layer 3 (Heuristic Verification): A scoring system adjusts the detection confidence based on process reputation (trusted system binary: -0.3), file path analysis (system paths only: -0.3; user data paths: +0.1), and ransom extension detection (.encrypted, .tmp_, .basta: +0.2). Detection is confirmed only if the adjusted score exceeds 0.85.'),
      sp(),
      p('Based on the pipeline outcome, each monitored process is classified into one of four categories for dashboard display. ALERT (red): the process passed all 3 layers and was quarantined. SUSPICIOUS (yellow): the process has at least one consecutive high-probability chunk (consecutive_high >= 1) but has not yet reached the sustained threshold. SUPPRESSED (gray): the process reached the sustained threshold but was rejected by the heuristic layer, confirming it as a benign write-heavy process. NORMAL (green): the process has not produced any high-probability chunks.'),
      sp(),
      p('Figure 3.5 illustrates the complete 3-layer detection pipeline with example traces for both a true positive (BlackBasta ransomware) and a suppressed false positive (dpkg package manager).'),
      sp(),
      caption('Figure 3.5  3-layer detection pipeline with example traces'),
      imgPara('trace_3layer_pipeline.drawio.png', 520, 550),
      sp(),

      subsec('3.8.3', 'eBPF Network Monitoring'),
      sp(),
      p('In addition to VFS I/O monitoring, the TRACE prototype attaches eBPF probes to network-related kernel functions to detect potential Command-and-Control (C2) communication:'),
      sp(),
      bullet('tcp_v4_connect: A kprobe/kretprobe pair captures outbound TCP connections, recording the destination IPv4 address and port for each monitored PID.'),
      bullet('udp_sendmsg: A kprobe on port 53 captures DNS queries, enabling detection of domain lookups to known malicious infrastructure.'),
      sp(),
      p('Network events are stored in a separate ring buffer (net_events, 1 MB) to avoid impacting the I/O monitoring path. The dashboard displays per-process network activity with external IP flagging (private vs public IP classification).'),
      sp(),

      subsec('3.8.4', 'Quarantine and Incident Response'),
      sp(),
      p('Upon confirmed detection, the system executes automatic quarantine by sending SIGSTOP to the ransomware process, immediately freezing it without termination. The quarantined process remains inspectable via /proc/{pid}/ for forensic analysis, and can be resumed (kill -CONT) if determined to be a false positive.'),
      sp(),
      p('The alert subsystem logs affected files in four forensic categories: (1) Encrypted files (READ then WRITE by the same process), (2) Written-only files (new files created by the ransomware), (3) Ransom notes (filtered by known filenames: readme.txt, how_to_decrypt.txt), and (4) Targeted-but-not-encrypted files (READ only, saved by the timely SIGSTOP). These categories enable precise incident response: encrypted files require backup restoration, while targeted files are confirmed safe.'),
      sp(),

      subsec('3.8.5', 'Web Dashboard'),
      sp(),
      p('The monitoring interface is implemented as a web application with a Flask backend serving a React/TypeScript frontend via WebSocket. The dashboard provides real-time visualisation of event rates, maximum probability timelines (clickable for per-process detail), a process table categorised by threat level (ALERT, SUSPICIOUS, NORMAL), expandable alert history with file forensics and CSV export, and a resource monitor tracking CPU utilisation and memory consumption. A persistent whitelist allows operators to suppress known benign processes from future monitoring.'),
      sp(),

      subsec('3.8.6', 'Performance Characteristics'),
      sp(),
      p('Table 3.6 reports the measured performance characteristics of the TRACE prototype during live ransomware testing.'),
      sp(),
      ieeeCaption(6, 'TRACE real-time performance characteristics'),
      new Table({
        width: { size: CW, type: WidthType.DXA },
        columnWidths: [3500, 2000, 2862],
        rows: [
          new TableRow({ children: [
            hCell('Metric', 3500), hCell('Value', 2000), hCell('Condition', 2862),
          ]}),
          new TableRow({ children: [
            dCell('Tokenisation latency', 3500), dCell('0.79 \u00B5s', 2000, true), dCell('Per event (1.27M ev/s)', 2862),
          ]}),
          new TableRow({ children: [
            dCell('Path reconstruction', 3500, false, true), dCell('1.06 \u00B5s', 2000, true, true), dCell('Per event', 2862, false, true),
          ]}),
          new TableRow({ children: [
            dCell('PyTorch forward pass (CPU)', 3500), dCell('0.58 ms', 2000, true), dCell('Per chunk (100 events)', 2862),
          ]}),
          new TableRow({ children: [
            dCell('Total CPU overhead', 3500, false, true), dCell('2.0%', 2000, true, true), dCell('Single-core at peak 1,668 ev/s', 2862, false, true),
          ]}),
          new TableRow({ children: [
            dCell('Memory (RSS)', 3500), dCell('383 MB', 2000, true), dCell('Model + BPF + Flask + React', 2862),
          ]}),
          new TableRow({ children: [
            dCell('Detection: HelloKitty', 3500, false, true), dCell('0.15 s', 2000, true, true), dCell('Full encryption, high RENAME', 2862, false, true),
          ]}),
          new TableRow({ children: [
            dCell('Detection: BlackBasta (LOFO)', 3500), dCell('0.21 s', 2000, true), dCell('Selective encryption, zero-day', 2862),
          ]}),
          new TableRow({ children: [
            dCell('Detection: Braincipher (zero-day)', 3500, false, true), dCell('3.07 s', 2000, true, true), dCell('Multi-threaded, never trained', 2862, false, true),
          ]}),
        ],
      }),
      sp(),
      p('BlackBasta was quarantined within 0.21 seconds with only 781 KB written (4 files encrypted out of tens of thousands), confirming that the real-time pipeline achieves sub-second response for even the most evasive ransomware family in the dataset.'),
      sp(),
    ],
  }],
});

// -- Generate --
Packer.toBuffer(doc).then(buf => {
  const path = require('path');
  const out = path.join(__dirname, 'chapter3_methodology.docx');
  fs.writeFileSync(out, buf);
  console.log(`Saved: ${out}`);
});
