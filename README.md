# Task-Axis and Timescale-Aware Multimodal Signal Analysis Framework

Official code and manuscript repository for:

> **Task-Axis and Timescale-Aware Multimodal Signal Analysis Framework: Disentangling Association, Redundancy, and Event-Locked Neural Cascades in Human Sleep**  
> **Author:** Haoxin Wang (`anke5995@outlook.com`)  
> **Affiliation:** School of Computer Science and Technology, Hangzhou Dianzi University, Hangzhou, China  
> **Journal:** *Biomedical Signal Processing and Control* (Elsevier, submitted)

---

## 1. Overview

Multimodal polysomnography (PSG) models routinely fuse electroencephalography (EEG), electrocardiography (ECG), and respiratory waveforms under the assumption that strongly coupled physiological systems universally improve clinical prediction. Evaluated across three independent public human PSG cohorts ($N = 1,119$ overnight recordings) with the subject strictly enforced as the independent statistical unit, this framework disentangles physiological association, informational redundancy, domain-shift regimes, and micro-scale event-locked cortical dynamics across four analytical stages:

1. **Representation Geometry & Cross-Cohort Shift**: Regularized canonical correlation analysis (CCA, $k \in \{8, 16, 32\}$) decomposes 30 s multimodal embeddings into orthogonal shared and private subspaces, revealing an exact double dissociation between EEG sleep staging (65.24% private vs. 48.94% shared) and respiratory event detection (AUROC 0.737 vs. 0.644; subject AHI $\rho = 0.516$ vs. $0.417$). Across cohorts, 128 Hz penultimate Wasserstein-1 ($W_1$) shift is lowest for single-lead EEG (`0.216`) and 2.2× larger for thoracic effort belts (`0.469`).
2. **Association vs. Redundancy & Confound Controls**: Cross-validated Minimum-Mutual-Information Partial Information Decomposition (MMI-PID) demonstrates that auxiliary respiration and 1 Hz cross-modal coupling are 100% redundant in calibrated 30 s staging and full-PSG overnight AHI estimation—even when standalone 1 Hz coupling beats 20/20 circular shifts on UCDDB ($\rho = 0.502$, $p_{\text{emp}} = 0.048$)—yet respiration provides positive unique ($+0.030$ bits) and synergistic ($+0.015$ bits) information on 30 s event detection. Hyperparameter-matched retraining on `>1.0 Hz` high-pass EEG and constant-amplitude zero-EDR ECG isolates low-frequency drift and morphological ECG-derived respiration confounds, while causal trailing 10 min normalization verifies online deployability.
3. **Validation-Only Equivalence Routing & Exact LOSO Stability**: Smallest-effect-size-of-interest (SESOI) equivalence pruning strictly on the validation cohort ($n = 99$) matches or improves upon fixed all-modality fusion across regimes: 6-channel spatial EEG provides the sole reliable in-domain staging gain ($+3.39 \pm 0.33$ pts; N1 recall $+10.6$ pts; adding respiration is equivalent to zero, $\text{TOST}_{\pm 0.5}\ p = 0.035$, $\text{BF}_{01} = 8.33$); 1 Hz Full PSG pruning removes 48.8% of coupling features while raising external AHI transfer ($+0.029$, 25/25 UCDDB LOSO folds); thoracic effort dominates obstructive-vs.-central subtyping (AUROC `0.837` vs. `0.584`); and under severe cross-site EEG degradation on ISRUC (`-13.6` pts), respiration reverses into a protective transfer buffer (`+1.41` pts across 100/100 LOSO folds) while ECG amplifies shift (`-1.78` pts).
4. **Artifact-Controlled Event-Locked Neural Cascade**: Full-night continuous OLS orthogonalization against EOG and Chin EMG ($\max|r| < 4 \times 10^{-12}$), cleanest-50% event rejection, low-frequency cutoff sweeps (`0.1–0.45 Hz` drift vs. `0.5/1.0/1.5–4.0 Hz` slow waves), six-region cortical topography, constant/jitter anchor perturbations, within-night trial shuffling, and objective airflow-recovery re-anchoring resolve a reproducible within-event sequence: **airflow recovery (`0 s`) → frontal-dominant `1.0–4.0 Hz` slow-wave peak (`+0.7 to +1.1 s`) → cortical `8–13 Hz` α surge (`+3.0 to +3.5 s`)** (`72.7%–76.6%` dual-responder consistency).

---

## 2. Public PSG Cohorts ($N = 1,119$)

All experiments rely exclusively on publicly archived, de-identified human PSG cohorts (not redistributed in this repository):

| Cohort | Subjects / Events | Signals | Annotations | Role | Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PhysioNet/CinC 2018** | 994 (`795 / 99 / 100`)<br>24,948 micro-events (`n=189`) | 6-ch EEG (`F3,F4,C3,C4,O1,O2`), EOG, EMG, ECG, Airflow, Chest, Abd, SaO₂ (`200 → 128 Hz`) | 5-stage sleep + arousal-conditioned respiratory events | Training, validation, in-domain test | [PhysioNet (ODC-BY)](https://physionet.org/content/challenge-2018/1.0.0/) |
| **ISRUC-Sleep Cohort I** | 100 | EEG, ECG, Respiration (`128 Hz`, cross-site montage) | 5-stage AASM sleep staging | External site-shift transfer, 100-fold LOSO | [ISRUC-Sleep](https://sleeptight.isr.uc.pt/) |
| **UCDDB** | 25<br>3,299 AASM events (`10–90 s`) | C4/C3/ECG (`128 Hz`), EOG/EMG (`64 Hz`), Flow/Rib/Abd/SpO₂ (`8 Hz`) | R&K staging + unconditioned clinical AASM respiratory events | Zero-shot external validation, 25-fold LOSO | [PhysioNet (ODC-BY)](https://physionet.org/content/ucddb/1.0.0/) |

---

## 3. Repository Structure

```text
.
├── README.md                                  # Project overview, structure, and reproduction guide
├── requirements.txt                           # Python dependencies (install PyTorch per platform)
│
├── src/                                       # Reusable core library
│   ├── data/
│   │   ├── challenge2018_loader.py            # PhysioNet Challenge 2018 (.hea/.mat/.arousal) reader
│   │   └── ucddb_loader.py                    # UCDDB (.rec via edfio and annotation) reader
│   ├── analysis/
│   │   ├── resp_eeg_coupling.py               # Cross-frequency coupling and circular-shift surrogates
│   │   ├── cardio_coupling.py                 # R-peak detection, HRV, RSA, and CPC features
│   │   └── representation_metrics.py          # Low-memory retrieval, CCA, and linear probe tools
│   ├── models/
│   │   ├── layers.py                          # 1D-CNN and residual encoder blocks
│   │   └── shared_space.py                    # Dual-modality encoder with InfoNCE objective
│   └── utils/
│       ├── io.py                              # Atomic JSON/NPY/NPZ writers with corrupt-file recovery
│       ├── signal.py                          # Anti-aliased resampling, bandpower, MAT v4 memmap I/O
│       └── stats.py                           # Tie-safe partial Spearman, bootstrap CI, LOSO jackknife
│
├── scripts/                                   # Unified reproducible pipeline scripts
│   ├── download_physionet_utils.py            # Shared resumable downloader utilities
│   ├── download_challenge2018.py              # Download PhysioNet Challenge 2018 records
│   ├── download_isruc.py                      # Download ISRUC-Sleep Cohort I records
│   ├── download_ucddb.py                      # Download UCDDB records
│   ├── build_epoch_dataset.py                 # Build 128 Hz 30 s epoch HDF5 dataset and splits
│   ├── build_multichannel_dataset.py          # Build 6-channel EEG memmap dataset
│   ├── build_chest_dataset.py                 # Build thoracic effort belt waveform dataset
│   ├── build_isruc_dataset.py                 # Build harmonized ISRUC-Sleep epoch dataset
│   ├── build_event_labels.py                  # Build merged epoch-level respiratory event labels
│   ├── build_coupling_blocks.py               # Compute 5 min block coupling and shift surrogates
│   ├── model_cross_attention_fusion.py        # Cross-attention fusion (CAF) gating module
│   ├── train_contrastive_pretrain.py          # Leave-one-out multimodal contrastive pretraining
│   ├── train_sleep_staging.py                 # Five-class 30 s sleep staging training and ablations
│   ├── train_event_detector.py                # 128 Hz respiratory event detector training
│   ├── train_confound_controls.py             # Matched-hyperparameter >1 Hz EEG and zero-EDR retrain
│   ├── eval_isruc_zero_shot.py                # Zero-shot cross-site staging evaluation on ISRUC
│   ├── eval_isruc_summary.py                  # Multi-seed ISRUC summary and paired statistics
│   ├── eval_ucddb_zero_shot.py                # Zero-shot external OSA evaluation on UCDDB
│   ├── eval_event_summary.py                  # Multi-seed event-detector aggregation
│   ├── eval_confound_ablations.py             # Spectral, EDR, and online causal normalization ablations
│   ├── eval_spo2_desaturation.py              # Pulse-oximetry desaturation index computation
│   ├── eval_subspace_probes.py                # Embedding subspace linear probes
│   ├── eval_overnight_ahi_coupling.py         # 1 Hz overnight AHI regression and sensor-subset benchmark
│   ├── audit_coupling_alignment.py            # Time-shift alignment sanity checks for coupling
│   ├── audit_coupling_blocks.py               # Block-level coupling significance analysis
│   ├── audit_coupling_surrogates.py           # Envelope and PAC circular-shift surrogate tests
│   ├── audit_statistical_equivalence.py       # Subject-level TOST equivalence and JZS Bayes factors
│   ├── audit_event_locked_causal.py           # Forward-only causal filter event-locked verification
│   ├── audit_representation_geometry.py       # Participation ratio, orthogonal CCA, and W1 shift audit
│   ├── audit_association_redundancy.py        # Cross-validated MMI-PID and 20-shift UCDDB null audit
│   ├── audit_task_adaptive_router.py          # Validation-only SESOI equivalence-pruning router
│   ├── audit_cross_dataset_loso.py            # Exact 100-fold ISRUC and 25-fold UCDDB LOSO stability
│   ├── audit_event_locked_controls.py         # Full-night OLS, Clean50%, cutoff sweep, topography, shifts
│   ├── audit_event_trial_ordering.py          # Single-event dual-responder ordering and airflow anchoring
│   ├── plot_svg_engine.py                     # Vector SVG/PDF rendering engine and spherical topomaps
│   ├── plot_figures_part1.py                  # Generate Figures 1 and 2 from JSON outputs
│   ├── plot_figures_part2.py                  # Generate Figures 3 and 4 from JSON outputs
│   ├── plot_paper_figures.py                  # Unified entrypoint for all 4 publication figures
│   └── pack_manuscript_submission.py          # Build flat LaTeX submission bundle and run compliance checks
│
├── tests/                                     # Automated regression test suite
│   ├── test_coupling_and_cardio.py
│   ├── test_io_and_event_locked.py
│   ├── test_representation_metrics.py
│   ├── test_stats_and_pid.py
│   └── test_training_utils.py
│
└── docs/                                      # Manuscript, figures, and submission bundle
    ├── figures/
    │   ├── fig1_overall_framework.{pdf,png}
    │   ├── fig2_representation_and_redundancy.{pdf,png}
    │   ├── fig3_routing_and_loso.{pdf,png}
    │   ├── fig4_event_locked_cascade.{pdf,png}
    │   └── html_src/fig{1..4}_*.html
    └── manuscript/
        ├── manuscript.tex                     # LaTeX manuscript source
        ├── manuscript.pdf                     # Compiled manuscript PDF
        ├── references.bib                     # Bibliography (30 references)
        ├── highlights.txt                     # Research highlights
        ├── cover_letter.txt                   # Cover letter source
        └── bspc_submission_package/           # Flat submission bundle
```

---

## 4. Installation & Tests

Python 3.10+ with PyTorch (GPU acceleration recommended for neural model training):

```bash
python -m venv .venv
# Activate virtual environment, then install dependencies:
pip install -r requirements.txt
pip install torch  # Select CUDA wheel matching your environment if using GPU
```

Run syntax validation and unit tests (covering SOS filtering, R-peak/coupling surrogates, MMI-PID identities, tie-safe partial Spearman, OLS orthogonality, checkpoint reload consistency, and atomic I/O):

```bash
python -m compileall -q src scripts tests
python -m pytest tests/ -v
```

---

## 5. Reproduction Pipeline

For multi-process NumPy/SciPy scripts, setting `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` avoids BLAS thread oversubscription. All output files are written atomically with resume support.

```bash
# 1. Download public PSG datasets
python scripts/download_challenge2018.py
python scripts/download_isruc.py
python scripts/download_ucddb.py

# 2. Build preprocessed 128 Hz datasets and subject-disjoint splits
python scripts/build_epoch_dataset.py
python scripts/build_multichannel_dataset.py --format npy
python scripts/build_chest_dataset.py
python scripts/build_isruc_dataset.py
python scripts/build_event_labels.py

# 3. Train representations, sleep staging, event detection, and confound controls
python scripts/train_contrastive_pretrain.py
python scripts/train_sleep_staging.py
python scripts/eval_isruc_zero_shot.py
python scripts/train_event_detector.py
python scripts/eval_ucddb_zero_shot.py
python scripts/train_confound_controls.py

# 4. Run analytical framework audits
python scripts/audit_representation_geometry.py
python scripts/audit_association_redundancy.py
python scripts/audit_task_adaptive_router.py
python scripts/audit_cross_dataset_loso.py
python scripts/audit_event_locked_controls.py
python scripts/audit_event_trial_ordering.py

# 5. Regenerate vector figures and compile manuscript bundle
python scripts/plot_paper_figures.py
python scripts/pack_manuscript_submission.py
```

---

## 6. Citation & Ethics

This study performs secondary analysis exclusively on publicly archived, de-identified human polysomnography datasets collected under their respective institutional review board approvals. If you use this code or framework, please cite:

```bibtex
@article{wang2026taskaxis,
  author  = {Wang, Haoxin},
  title   = {Task-Axis and Timescale-Aware Multimodal Signal Analysis Framework: Disentangling Association, Redundancy, and Event-Locked Neural Cascades in Human Sleep},
  journal = {Biomedical Signal Processing and Control},
  year    = {2026},
  note    = {Submitted}
}
```
