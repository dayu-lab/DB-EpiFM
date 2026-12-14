# Reproducibility Changes

This package includes the following repository-preparation updates.

## Licensing and attribution

- Added the root MIT `LICENSE` for DB-EpiFM.
- Added `THIRD_PARTY_NOTICES.md` describing the relationship to CBraMod.
- Added the original CBraMod MIT license at `LICENSES/CBraMod-LICENSE`.

## Computational environment

- Documented the pretraining workstation and core software versions from
  Section 3.1.2 in [ENVIRONMENT.md](ENVIRONMENT.md). The reported setup
  uses Python 3.11.7, PyTorch 2.1.2 and CUDA 12.1.
- Updated [requirements-full.txt](requirements-full.txt) for Linux x86-64.
  The file selects `torch==2.1.2+cu121` from the PyTorch CUDA index and
  pins NumPy 1.26.4 for compatibility. The environment guide links to the
  earlier package snapshot and describes the GPU verification steps.
- Documented a separate CPU environment for checking the public statistics.

## Main-experiment statistical analysis

- Updated the CHB-MIT and TUEV scores during manuscript revision. The
  [results update](README.md#main-experiment-statistical-analysis) describes
  the earlier export and the scope of the correction.
- Listed the [ten shared seeds](README.md#random-seeds) and explained how the
  five CHB-MIT fold scores are averaged within each run.
- Set [compute_statistics.py](supplementary/statistical_analysis/compute_statistics.py)
  to read the adjacent [seed_level_scores.csv](supplementary/statistical_analysis/seed_level_scores.csv)
  by default. The `--input` and `--output-dir` options remain available.
- Added a [guide to the manuscript](README.md#guide-to-the-manuscript)
  that connects each comparison table to its inputs or generated outputs.

## Portable paths

All personal Windows paths were replaced with repository-relative defaults.
The scripts assume commands are launched from the repository root and use this
layout by default:

```text
data/
├── raw/
└── processed/
checkpoints/
outputs/
```

Users can override paths through command-line arguments where those arguments
are available.

## Boolean command-line arguments

Unsafe `type=bool` declarations were replaced by a strict `str2bool` parser.
The affected arguments now accept both explicit values and bare flags:

```bash
python pretrain_main.py --parallel true --need_mask false
python pretrain_main.py --parallel
python finetune_main.py --frozen false --use_pretrained_weights true
```

Accepted values are `true/false`, `yes/no`, `on/off`, and `1/0`, without case
sensitivity.
