# eBPF VFS-layer monitoring for Linux ransomware detection

Code accompanying the IEEE Access article *eBPF-Based VFS Monitoring for Linux Ransomware Detection* (Phiboon and Rassameeroj, 2026).

The prototype attaches eBPF probes to the Linux VFS layer, encodes each file I/O event as two 10-bit tokens, and classifies per-process token sequences with a stateful μLSTM (182,849 parameters). A three-layer decision stage (probability gate, three consecutive chunks, heuristic score adjustment) decides whether to raise an alert.

## Dataset

The VFS I/O trace corpus (682 recordings: 494 malware-session traces from fourteen Linux ransomware families and 188 benign-workload recordings) is available on Kaggle:
<https://www.kaggle.com/datasets/brokenin/ransomware-ebpf-io-dataset-v478>

No malware binaries are distributed. The SHA-256 hashes of all 63 candidate binaries, and the reason each excluded binary did not enter the dataset, are listed in Supplementary Table S1 of the article; the samples can be obtained from MalwareBazaar.

## Repository layout

| Path | Contents |
|---|---|
| `inference/` | Real-time pipeline: eBPF program (`bpf_program.py`), tokenizer, WaR/RaR flags, per-process state, μLSTM loader, heuristic layer (`heuristics.py`, conditions 1a–6 including 5b), alerting, dashboard and web front-end, benchmark and workload scripts |
| `Orchestrator_Benign/` | Sensor used for dataset collection (`sensor_full.py`) and the scripted benign workloads |
| `Orchestrator_rw/` | Malware orchestrator for the sandbox VM (run control, per-family launch profiles). Copy `malware_config.example.json` to `malware_config.json` and fill in local paths and hashes |
| `Data_preproc/` | Dataset construction, labelling, validation and the scripts that build tables and figures |
| `ML_Pipeline/training/` | Leave-one-family-out (LOFO) training (`lofo_pipeline.py`, `lofo_run_family.py`), pre-tokenization, final model, Kaggle/Colab notebooks for the ablations |
| `ML_Pipeline/evaluation/` | Aggregation, baselines (Random Forest, SVM, streaming forest), bootstrap confidence intervals, replay of real recordings |
| `results/revision_r1/` | Scripts and summary outputs for the revised article: operating points and matched-FPR evaluation, clustered bootstrap, deployed-rule replay, rename stratification, aggregate-feature baselines (V0/V1/V2), event-loss replay, sensor overhead and kernel hook-path checks |
| `models/` | Trained checkpoints (`clear_ulstm_merged_final.pth` is the deployed model) |
| `results/metrics.json` | Headline metrics used in the article |

The LOFO splits hold out one ransomware family per fold; the family list and the split logic are defined in `ML_Pipeline/training/lofo_pipeline.py`.

## Setup

Python 3.13 or later is required.

```bash
uv sync            # or: pip install -r requirements.txt
```

The live sensor needs a Linux kernel with eBPF support (tested on Linux 6.8, ext4), BCC, and root privileges. The deployed configuration (gate 0.85, three consecutive 100-event chunks, heuristic layer) runs as:

```bash
cd inference
sudo python3 trace_dashboard.py --config trace.yaml
```

Set `alert.action: log` in `trace.yaml` to run without terminating or suspending processes. `inference/install.sh` and `inference/trace.service` install it as a systemd service.

## Safety

The orchestrator executes live ransomware. Run it only inside an isolated, snapshot-restorable virtual machine with no network access to production systems.

## Citation

If you use this code or the dataset, please cite the IEEE Access article (citation details will be added on publication).

## License

MIT, see `LICENSE`.
