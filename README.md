# DB-EpiFM

**A Dual-Branch Foundation Model for Epilepsy-related EEG Representation Learning**

This repository contains the official implementation of DB-EpiFM. The model
jointly learns waveform and frequency-band representations through a
temporal-spatial branch and a spectral-spatial branch. It is pretrained on
TUEP and TUSZ using self-supervised learning and evaluated on three downstream
EEG classification tasks.

[Model overview](#model-overview) · [Pretrained checkpoint](#pretrained-weights) · [Setup](#environment) · [Fine-tuning](#fine-tuning) · [Reproducibility](#reproducibility)

![DB-EpiFM overview showing joint pretraining of two EEG branches and transfer to three downstream classification tasks](assets/db-epifm-overview.png)

*DB-EpiFM uses the pretrained representations for abnormal EEG detection on TUAB,
seizure detection on CHB-MIT, and epileptiform event classification on TUEV.*

## Model Overview

[![DB-EpiFM architecture showing the temporal-spatial and spectral-spatial branches, their masked reconstruction objectives, and cross-branch alignment](assets/db-epifm-pretraining.png)](assets/db-epifm-pretraining.png)

### Temporal-spatial branch

Each EEG recording is divided into 1-s channel-wise patches. A convolutional patch encoder maps each patch to an embedding, after which asymmetric conditional positional encoding and criss-cross Transformer blocks are used to model temporal and spatial dependencies.

### Spectral-spatial branch

For each EEG channel, spectral features are computed over five frequency bands:

| Band | Frequency range |
|---|---:|
| Delta | 0.5–4 Hz |
| Theta | 4–8 Hz |
| Alpha | 8–13 Hz |
| Beta | 13–30 Hz |
| Gamma | 30–45 Hz |

Each channel-band token is constructed from absolute and relative band-power information and processed by a dedicated spectral-spatial encoder.

### Pretraining objective

DB-EpiFM is optimized with two masked reconstruction losses and a cross-branch alignment loss:

$$
L = L_{ts} + L_{ss} + \lambda_{\mathrm{align}} L_{\mathrm{align}}.
$$

The main experiments use:

- temporal-spatial mask ratio: **0.15**
- spectral-spatial mask ratio: **0.15**
- cross-branch alignment weight: **0.10**

### Downstream fusion

During fine-tuning, the reconstruction heads and alignment projection heads are removed.

The spectral-spatial representation is first averaged across the frequency-band dimension to obtain a channel-wise spectral representation. It is then broadcast across the temporal-patch dimension, scaled by a learnable fusion coefficient initialized to **0.1**, and residually added to the temporal-spatial representation. The fused representation is subsequently passed to the task-specific classifier.

---

## Main Pretraining Configuration

| Setting | Value |
|---|---:|
| Sampling rate | 200 Hz |
| Channels | 16 |
| Pretraining window | 30 s |
| Patch duration | 1 s |
| Input shape | 16 × 30 × 200 |
| Hidden dimension | 200 |
| Feed-forward dimension | 800 |
| Transformer layers | 12 |
| Attention heads | 8 |
| TS mask ratio | 0.15 |
| SS mask ratio | 0.15 |
| Alignment weight | 0.10 |
| Batch size | 128 |
| Epochs | 40 |
| Optimizer | AdamW |
| Learning rate | 5e-5 |
| Weight decay | 5e-2 |
| Scheduler | CosineAnnealingLR |
| Gradient clipping | 1.0 |

---

## Repository Structure

```text
DB-EpiFM/
├── assets/                         # Model figures for this README
├── datasets/                       # PyTorch datasets and data loaders
├── models/                         # DB-EpiFM backbone and downstream models
├── processing/                     # Dataset preprocessing scripts
├── supplementary/
│   ├── data_leakage_audit/         # Patient-level leakage-audit materials
│   └── statistical_analysis/      # Ten-run scores and manuscript statistics
├── splits/                         # Fixed patient-level fold definitions
├── utils/                          # Shared utility functions
├── pretrain_main.py                # Pretraining entry point
├── pretrain_trainer.py             # Pretraining loop
├── finetune_main.py                # Fine-tuning entry point
├── finetune_trainer.py             # Fine-tuning and evaluation loop
├── ENVIRONMENT.md                  # Software and hardware environment
├── requirements-full.txt           # Additional dependency snapshot
├── THIRD_PARTY_NOTICES.md          # Third-party attribution
├── LICENSES/                       # Third-party licenses
└── LICENSE                         # Project license
```

---

## Environment

The experiments reported in the manuscript were conducted with:

- Ubuntu 22.04.5 LTS
- Python 3.11.7
- PyTorch 2.1.2
- CUDA 12.1
- NVIDIA GeForce RTX 4090 GPU with 24 GB memory
- Intel Core i9-13900K CPU
- 128 GB system memory

A minimal Python environment can be created as follows:

```bash
conda create -n db-epifm python=3.11.7 -y
conda activate db-epifm
```

Install PyTorch 2.1.2 for CUDA 12.1:

```bash
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
```

Install the main runtime and preprocessing dependencies:

```bash
pip install lmdb mne pyEDFlib numpy scipy scikit-learn einops tqdm pandas matplotlib
```

See [ENVIRONMENT.md](ENVIRONMENT.md) for the reported software and hardware environment.

---

## Data

The original EEG recordings are **not redistributed** in this repository. Users must obtain TUEP, TUSZ, TUAB, TUEV, and CHB-MIT from their official providers and comply with the corresponding licenses and data-use requirements.

The provided preprocessing scripts are located in:

```text
processing/
├── TU_for_pretrain.py
├── processing_chbmit.py
├── processing_tuab.py
├── processing_tuev.py
└── processing_tuev_3class.py
```

The downstream preprocessing scripts are configured for the dataset layouts used in this project, including TUAB v3.0.1, TUEV v2.0.1, and CHB-MIT Scalp EEG Database v1.0.0.

---

## Common TUH Bipolar Montage

TUEP, TUSZ, TUAB, and TUEV are converted to the following common 16-channel TCP bipolar montage:

```text
FP1-F7
F7-T3
T3-T5
T5-O1
FP2-F8
F8-T4
T4-T6
T6-O2
FP1-F3
F3-C3
C3-P3
P3-O1
FP2-F4
F4-C4
C4-P4
P4-O2
```

CHB-MIT is converted to the corresponding fixed 16-channel bipolar montage defined in `processing/processing_chbmit.py`.

---

## Pretraining Data Preparation

DB-EpiFM is pretrained on **TUEP + TUSZ**.

Before signal preprocessing, patient identifiers appearing in downstream **TUAB** or **TUEV** are excluded from the pretraining pool at the patient level.

The pretraining preprocessing pipeline performs the following operations:

1. patient-level overlap removal between TUEP/TUSZ and TUAB/TUEV;
2. conversion to the common 16-channel TCP bipolar montage;
3. resampling to 200 Hz;
4. 0.3–75 Hz band-pass filtering;
5. 60 Hz notch filtering;
6. removal of the first 30 s of each recording;
7. segmentation into non-overlapping 30-s windows;
8. amplitude-based quality control;
9. scaling and storage as `float32`;
10. storage in LMDB format.

The preprocessing script can be run with:

```bash
python processing/TU_for_pretrain.py \
    --tuep_root ./data/raw/TUEP \
    --tusz_root ./data/raw/TUSZ \
    --tuab_root ./data/raw/TUAB \
    --tuev_root ./data/raw/TUEV \
    --output_lmdb ./data/processed/pretraining/tuep_tusz_no_tuab_tuev_overlap.lmdb
```

The resulting LMDB is expected at:

```text
data/processed/pretraining/
└── tuep_tusz_no_tuab_tuev_overlap.lmdb
```

Each pretraining sample has shape:

```text
(16, 30, 200)
```

corresponding to:

```text
(channels, temporal patches, samples per patch)
```

---

## Patient-Level Data-Leakage Audit

Patient-level independence between the TUEP/TUSZ pretraining corpus and the downstream TUAB/TUEV datasets was explicitly audited before signal preprocessing.

The audit identified:

- **887** downstream patient identifiers in the exclusion list;
- **101** overlapping pretraining patients actually removed from TUEP/TUSZ;
- **2,195** pretraining EDF recordings removed because of patient overlap;
- **162,617** retained non-overlapping 30-s pretraining windows;
- approximately **1,355.1 h** of EEG after preprocessing.

The released audit materials are available under:

```text
supplementary/data_leakage_audit/
├── Data_Leakage_Audit_Report.md
├── Data_Leakage_Audit_Report.pdf
├── Data_Leakage_Audit_Report.tex
├── audit_summary.json
├── tables/
└── manifests_sanitized/
```

The released manifests use pseudonymous patient hashes and dataset-relative paths. Raw patient identifiers, raw EDF recordings, derived EEG windows, local absolute paths, and LMDB databases are not redistributed.

---

## Pretraining

After preparing the LMDB database, run:

```bash
python pretrain_main.py \
    --dataset_dir ./data/processed/pretraining/tuep_tusz_no_tuab_tuev_overlap.lmdb \
    --model_dir ./outputs/pretraining \
    --cuda 0 \
    --epochs 40 \
    --batch_size 128 \
    --lr 5e-5 \
    --weight_decay 5e-2 \
    --mask_ratio 0.15 \
    --freq_mask_ratio 0.15 \
    --sf_fs 200 \
    --sf_bands "0.5-4,4-8,8-13,13-30,30-45" \
    --lambda_align 0.10 \
    --parallel false
```

Important arguments:

| Argument | Description |
|---|---|
| `--dataset_dir` | Path to the pretraining LMDB database |
| `--model_dir` | Directory for checkpoints and logs |
| `--mask_ratio` | Temporal-spatial masked reconstruction ratio |
| `--freq_mask_ratio` | Spectral-spatial masked reconstruction ratio |
| `--sf_fs` | Sampling rate for spectral feature extraction |
| `--sf_bands` | Frequency-band definitions |
| `--lambda_f` | Spectral reconstruction loss weight |
| `--lambda_align` | Cross-branch alignment loss weight |
| `--parallel` | Enable or disable data parallelism |

Boolean arguments accept `true/false`, `yes/no`, `on/off`, or `1/0`.

---

## Pretrained Weights

Download `DB-EpiFM_pretrain.pth` from [Hugging Face](https://huggingface.co/dayu-lab/DB-EpiFM).

For the default fine-tuning configuration, place the checkpoint at:

```text
DB-EpiFM/
└── checkpoints/
    └── DB-EpiFM_pretrain.pth
```

or provide its location explicitly using `--foundation_dir`.

---

## Downstream Tasks

DB-EpiFM is evaluated on three epilepsy-related clinical EEG tasks:

| Dataset | Task | Classes |
|---|---|---:|
| TUAB | Clinical abnormal EEG detection | Normal / Abnormal |
| CHB-MIT | Seizure detection | Non-seizure / Seizure |
| TUEV | Epileptiform EEG event classification | SPSW / GPED / PLED |

TUAB is treated as an **abnormal-versus-normal EEG classification task**, not as seizure detection.

---

## TUAB Preprocessing

The provided TUAB preprocessing script expects the raw dataset under:

```text
data/raw/TUAB/v3.0.1/edf/
```

Run:

```bash
python processing/processing_tuab.py
```

The processed data are stored as:

```text
data/processed/tuab/
├── train/
├── val/
└── test/
```

The official TUAB training and evaluation partitions are retained. The validation subset is constructed from the official training partition at the patient level so that windows from the same patient cannot cross the constructed subsets.

Signals are converted to the common 16-channel TCP bipolar montage, resampled to 200 Hz, filtered at 0.3–75 Hz with a 60 Hz notch filter, and divided into non-overlapping 10-s windows.

Each sample is stored as a pickle file containing:

```python
{"X": eeg_signal, "y": label}
```

---

## CHB-MIT Preprocessing

The provided CHB-MIT preprocessing script expects:

```text
data/raw/CHBMIT/chb-mit-scalp-eeg-database-1.0.0/
```

Run:

```bash
python processing/processing_chbmit.py
```

The final processed dataset is stored under:

```text
data/processed/chbmit/process_2/
└── by_subject/
    ├── chb01/
    ├── chb02/
    └── ...
```

CHB-MIT is evaluated using patient-level five-fold cross-validation. Cases
corresponding to the same subject are grouped before partitioning. In
particular, `chb01` and `chb21`, which correspond to recordings from the same
subject, are assigned to the same patient group and are never separated across
training, validation, or test subsets. No patient group is shared across the
three subsets, and every patient group appears in the held-out test partition
of exactly one fold. The fixed fold definitions are provided in
`splits/chbmit_patient_5fold.json`.

The preprocessing script discovers all available `chb??` case directories,
including `chb12`, `chb13`, and `chb17`. Signals are converted to the fixed
16-channel bipolar montage, resampled to 200 Hz, band-pass filtered at
0.3–75 Hz, and notch filtered at 60 Hz before segmentation into
non-overlapping 10-s windows. A window is labeled as seizure if it has a
positive overlap with an annotated seizure interval.

Each sample is stored as:

```python
{
    "X": eeg_signal,
    "y": label,
    "case_id": case_id,
    "recording_id": recording_id,
    "sampling_rate": 200,
    "unit": "uV"
}
```

---

## TUEV Three-Class Preprocessing

DB-EpiFM uses the following three epileptiform-event categories from TUEV:

| Original TUEV label | Event | Model label |
|---:|---|---:|
| 1 | SPSW | 0 |
| 2 | GPED | 1 |
| 3 | PLED | 2 |

Eye movement, artifact, and background categories are excluded.

TUEV annotations are provided at the channel level. To construct
event-level samples, retained annotations are deduplicated using the
pair of recording file and event-center second. Annotation rows from
multiple channels that correspond to the same event therefore produce
one 16-channel EEG sample.

For every unique SPSW, GPED, or PLED event, a fixed 10-s multichannel
window centered on the event is extracted. Eye movement, artifact, and
background annotations are excluded.

The preprocessing script expects:

```text
data/raw/TUEV/v2.0.1/edf/
```

Run:

```bash
python processing/processing_tuev_3class.py
```

The model-compatible output is stored under:

```text
data/processed/tuev_3class/processed/
├── processed_train/
├── processed_eval/
└── processed_test/
```

The official training partition is divided into patient-disjoint training and validation subsets using an 80:20 split. The official evaluation partition is retained as the test set.

After event-level deduplication and patient-level partitioning, the
three-class TUEV dataset contains:

| Split | SPSW | GPED | PLED | Total |
|---|---:|---:|---:|---:|
| Training | 128 (3.7%) | 1,931 (56.0%) | 1,392 (40.3%) | 3,451 |
| Validation | 13 (1.1%) | 493 (43.1%) | 637 (55.7%) | 1,143 |
| Test | 46 (2.9%) | 822 (52.2%) | 707 (44.9%) | 1,575 |
| Total | 187 | 3,246 | 2,736 | 6,169 |

The preprocessing summary records the number of original channel-level
annotation rows, retained three-class rows, duplicate channel rows
removed during event-level deduplication, unique events, and final
class counts. Label conflicts associated with the same recording and
event-center second are treated as errors rather than being resolved
silently.

Each sample contains:

```python
{"signal": eeg_signal, "label": label}
```

with an EEG signal shape of:

```text
(16, 2000)
```

which is reshaped by the data loader to:

```text
(16, 10, 200)
```

---

## Fine-Tuning

Download `DB-EpiFM_pretrain.pth` and place it under:

```text
./checkpoints/DB-EpiFM_pretrain.pth
```

### TUAB: clinical abnormal EEG detection

```bash
python finetune_main.py \
    --downstream_dataset TUAB \
    --datasets_dir ./data/processed/tuab \
    --num_of_classes 2 \
    --foundation_dir ./checkpoints/DB-EpiFM_pretrain.pth \
    --model_dir ./outputs/finetuning/tuab \
    --cuda 0 \
    --epochs 50 \
    --batch_size 32 \
    --lr 1e-5 \
    --weight_decay 1e-2 \
    --use_pretrained_weights true \
    --frozen false \
    --multi_lr true
```

### CHB-MIT: seizure detection

```bash
python finetune_main.py \
    --downstream_dataset CHB-MIT \
    --datasets_dir ./data/processed/chbmit/process_2 \
    --split_manifest ./splits/chbmit_patient_5fold.json \
    --num_of_classes 2 \
    --foundation_dir ./checkpoints/DB-EpiFM_pretrain.pth \
    --model_dir ./outputs/finetuning/chbmit \
    --cuda 0 \
    --epochs 50 \
    --batch_size 32 \
    --lr 1e-5 \
    --weight_decay 1e-2 \
    --use_pretrained_weights true \
    --frozen false \
    --multi_lr true
```

For CHB-MIT, omitting `--fold` runs all five patient-level folds for the
specified seed. To run only one fold, add `--fold 1` (or another fold number
from 1 to 5). Each manuscript run consists of a complete five-fold
cross-validation. The five held-out test-fold scores are averaged to obtain
one run-level result.

### TUEV: three-class epileptiform-event classification

```bash
python finetune_main.py \
    --downstream_dataset TUEV \
    --datasets_dir ./data/processed/tuev_3class/processed \
    --num_of_classes 3 \
    --foundation_dir ./checkpoints/DB-EpiFM_pretrain.pth \
    --model_dir ./outputs/finetuning/tuev \
    --cuda 0 \
    --epochs 50 \
    --batch_size 32 \
    --lr 1e-5 \
    --weight_decay 1e-2 \
    --use_pretrained_weights true \
    --frozen false \
    --multi_lr true
```

### Random seeds

The main comparisons use the same ten seeds for all eight methods. Pass
`--seed 3407`, for example, to run fine-tuning with the first seed listed below.

```text
3407, 3410, 3413, 3416, 3419, 3422, 2024, 2025, 2026, 2027
```

For CHB-MIT, one run covers all five [patient-level folds](splits/chbmit_patient_5fold.json).
For each metric, the five held-out fold scores are averaged to produce one
score per seed. The analysis then calculates the mean and sample standard
deviation across the ten seed-level scores.

---

## Reproducibility

The repository provides the DB-EpiFM [implementation](models/),
[preprocessing scripts](processing/), [pretraining](pretrain_main.py) and
[fine-tuning](finetune_main.py) code, [pretrained weights](#pretrained-weights),
[environment details](ENVIRONMENT.md), [split definitions](splits/), and
[patient-level leakage checks and audit manifests](supplementary/data_leakage_audit/).
Original EEG recordings are not redistributed.

### Main-experiment statistical analysis

Use the [analysis script](supplementary/statistical_analysis/compute_statistics.py)
to recalculate summary statistics, confidence intervals, and statistical tests
from the public [seed-level scores](supplementary/statistical_analysis/seed_level_scores.csv).
This calculation starts from the reported scores and runs on a CPU without
the EEG datasets or model weights.


The CSV contains 720 rows covering eight methods, three datasets, three
metrics per dataset, and [ten seeds](#random-seeds). Each row identifies the
dataset, model, metric, seed, and score. Scores are percentages reported to
two decimal places.

#### Run the analysis

From the repository root, install the statistical dependencies and run the
script with its default input, `seed_level_scores.csv`.

```bash
python -m pip install numpy pandas scipy
python supplementary/statistical_analysis/compute_statistics.py
```

To specify an input file and a separate output directory, use the following
command. An XLSX input also requires `openpyxl`.

```bash
python supplementary/statistical_analysis/compute_statistics.py --input supplementary/statistical_analysis/seed_level_scores.csv --output-dir ./analysis_results
```

#### Guide to the manuscript

By default, the script writes its results to
`supplementary/statistical_analysis/analysis_outputs/`. The table below
maps the manuscript to the relevant source files and generated outputs.

| Manuscript | What to check | Source or generated output |
|---|---|---|
| Section 3.2.3 | Metric definitions and statistical methods | [Metric calculations](finetune_evaluator.py) and [statistical analysis](supplementary/statistical_analysis/compute_statistics.py) |
| Table 4 and Section 3.4 | CHB-MIT means and sample standard deviations | `model_mean_sd.csv`, filtered to `CHB-MIT` |
| Table 5 | TUEV class counts after event-level deduplication | [Class distribution](#tuev-three-class-preprocessing) and [preprocessing script](processing/processing_tuev_3class.py) |
| Table 6 and Section 3.5 | TUEV means and sample standard deviations | `model_mean_sd.csv`, filtered to `TUEV` |
| Table 7 and Sections 3.4–3.6 | Reported Δ (`delta_table_pp`), paired mean differences (`delta_pp`), 95% intervals, adjusted p-values, and rank-biserial correlations against the strongest baseline | `table7_comparisons.csv` |
| Section 3.6 | Friedman tests, Kendall’s W, and all seven baseline comparisons per metric | `all_pairwise_comparisons.csv` |

The output directory also contains a copy of the analysis input and
`analysis_metadata.json`, which records the input checksum, software
versions, and analysis settings.

#### Statistical methods

The script pairs scores by seed. For each dataset and metric, it runs a
Friedman test across the eight methods and reports Kendall’s W. It uses
exact two-sided Wilcoxon signed-rank tests with full sign enumeration,
including tied absolute differences, and applies the Holm correction
across the seven DB-EpiFM versus baseline comparisons.

For each dataset and metric, the script selects the baseline with the
highest mean score. Both comparison CSVs report two differences in
percentage points (DB-EpiFM minus baseline).

- **`delta_table_pp`** reproduces Δ in Table 7. The script rounds each
  model's mean to two decimal places using `ROUND_HALF_UP`, as displayed
  in Tables 3, 4, and 6, then subtracts the baseline mean from the
  DB-EpiFM mean.
- **`delta_pp`** is the mean of the paired differences across seeds,
  computed before rounding either model's mean.

For example, CHB-MIT sensitivity gives 86.86 − 81.40 = 5.46 for
`delta_table_pp` and 86.859 − 81.404 = 5.455 for `delta_pp`.

The Wilcoxon test, rank-biserial correlation, and 95% BCa interval for
the mean difference use the paired seed-level differences without further
rounding. The bootstrap uses 10,000 resamples with a fixed seed of
`20261006`. Input scores are never modified to match manuscript values.

See the [reproducibility change log](REPRODUCIBILITY_CHANGES.md) for
additional implementation details.

---

## Acknowledgements

Parts of this implementation are adapted from the official implementation of **CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding**.

CBraMod repository:

```text
https://github.com/wjq-learning/CBraMod
```

Please see:

```text
THIRD_PARTY_NOTICES.md
LICENSES/CBraMod-LICENSE
```

for attribution and third-party license information.

Reference:

```bibtex
@inproceedings{wang2025cbramod,
  title={{CB}raMod: A Criss-Cross Brain Foundation Model for {EEG} Decoding},
  author={Jiquan Wang and Sha Zhao and Zhiling Luo and Yangxuan Zhou and Haiteng Jiang and Shijian Li and Tao Li and Gang Pan},
  booktitle={The Thirteenth International Conference on Learning Representations},
  year={2025},
  url={https://openreview.net/forum?id=NPNUHgHF2w}
}
```

---

## License

The source code in this GitHub repository is released under the MIT License. See `LICENSE`.

Third-party notices and the original CBraMod license are provided in:

```text
THIRD_PARTY_NOTICES.md
LICENSES/CBraMod-LICENSE
```

Pretrained weights are distributed separately through the DB-EpiFM Hugging Face repository; please refer to the model repository for the applicable model license.

---

## Contact

For questions about the code, preprocessing pipeline, or reproducibility, please [open a GitHub issue](https://github.com/dayu-lab/DB-EpiFM/issues).
