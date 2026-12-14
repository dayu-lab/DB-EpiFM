# Computational environment

Use the [statistics setup](#statistics-only) to check the manuscript tables
from the public scores. For preprocessing and model training, use the
[Linux setup](#linux-training-environment).

## Reported pretraining setup

Section 3.1.2 of the manuscript describes the following workstation.

| Component | Configuration |
|---|---|
| Operating system | Ubuntu 22.04.5 LTS |
| CPU | Intel Core i9-13900K |
| System memory | 128 GB |
| GPU | One NVIDIA GeForce RTX 4090 with 24 GB of memory |
| Python | 3.11.7 |
| PyTorch | 2.1.2 |
| CUDA | 12.1 |

## Linux training environment

Run the commands below from the repository root on Linux x86-64 with Conda
and an NVIDIA driver compatible with CUDA 12.1. Check GPU visibility with
`nvidia-smi` before creating the environment.

```bash
conda create -n db-epifm python=3.11.7 pip -y
conda activate db-epifm
python -m pip install -r requirements-full.txt
python -m pip check
```

[requirements-full.txt](requirements-full.txt) selects the
[PyTorch 2.1.2 CUDA 12.1 wheel](https://pytorch.org/get-started/previous-versions/#v212)
and pins the preprocessing, training and evaluation dependencies.
The supporting package versions constitute an installation recipe.
Section 3.1.2 specifies the core versions in the table above.

For a fresh installation, the recipe uses NumPy 1.26.4 to avoid
[NumPy 2 binary compatibility issues](https://numpy.org/doc/stable/user/troubleshooting-importerror.html)
with older extensions. The [earlier package snapshot](https://github.com/dayu-lab/DB-EpiFM/blob/4c9e4ea10fe67be0fc3e53cd642d6ae868f76598/requirements-full.txt)
records NumPy 2.1.2 and includes development tools and Windows-specific
packages outside the Linux runtime.

### Verify the installation

Check the interpreter, CUDA build, library imports and a NumPy-to-GPU
round trip before starting a training run.

```bash
python - <<'PY'
import sys
import einops, lmdb, matplotlib, mne, pandas, pyedflib, scipy, sklearn, tqdm
import numpy as np
import torch
from ptflops import get_model_complexity_info
from torchinfo import summary

print("Python", sys.version.split()[0])
print("PyTorch", torch.__version__, "CUDA build", torch.version.cuda)
print("NumPy", np.__version__, "SciPy", scipy.__version__)
assert sys.version_info[:3] == (3, 11, 7)
assert torch.__version__.split("+")[0] == "2.1.2"
assert torch.version.cuda == "12.1"
assert torch.cuda.is_available(), "Check GPU visibility and the NVIDIA driver"
print("GPU", torch.cuda.get_device_name(0))
x = np.arange(4, dtype=np.float32)
np.testing.assert_array_equal(torch.from_numpy(x).cuda().cpu().numpy(), x)
PY
```

See the README for [pretraining](README.md#pretraining) and
[fine-tuning](README.md#fine-tuning) commands.

## Statistics only

The public [seed-level scores](supplementary/statistical_analysis/seed_level_scores.csv)
can be analyzed on a CPU without the training environment. The following
package versions were used in a separate check of the public analysis script.

```bash
conda create -n db-epifm-stats python=3.13.5 pip -y
conda activate db-epifm-stats
python -m pip install numpy==2.1.3 pandas==2.2.3 scipy==1.15.3
python -m pip check
python supplementary/statistical_analysis/compute_statistics.py
```

The script reads `seed_level_scores.csv` beside the script by default.
Use `--input` to supply another file. XLSX input also requires `openpyxl`.
The default output directory is
`supplementary/statistical_analysis/analysis_outputs/`.
Check `analysis_metadata.json` for the input checksum, software versions
and bootstrap settings. The [manuscript guide](README.md#guide-to-the-manuscript)
maps generated files to tables and sections.
