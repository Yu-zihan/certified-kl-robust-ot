# LV certificates for KL robust optimal transport

Code accompanying *Certified Bounds for KL-Constrained Robust Optimal Transport
via ϵ-Contamination Sets*. Software version: **0.5.0**.

The implementation constructs linear vacuous (LV) inner and outer approximations
of KL ambiguity sets, computes lower and upper transport bounds using
augmented balanced OT, and uses these bounds to screen compatibility decisions.
Throughout the code, KL is oriented as `KL(nominal || candidate)`.

This distribution contains the numerical source, examples, experiment drivers,
tests, and frozen inputs and results. The [reproduction guide](docs/REPRODUCING.md)
maps the experiment outputs to the manuscript and identifies the historical
records used for comparison.

## Quick start

The paper experiments require Python 3.11 or newer. We recommend Python 3.13.
You can run them on a CPU using the included data, without downloading CIFAR
images or model weights.

If you already have the repository, open a terminal in its root folder.
Otherwise, clone it first.

```bash
git clone https://github.com/Yu-zihan/certified-kl-robust-ot.git
cd certified-kl-robust-ot
```

Choose **one** of the following ways to create and activate an environment.

### Conda

Use a terminal where Conda is available, such as Anaconda Prompt on Windows.

```bash
conda create -n klrot python=3.13 pip -y
conda activate klrot
```

### Python venv

These commands assume Python 3.13 is installed. Adjust the version if you
use another supported Python release.

On macOS or Linux, use Bash or Zsh.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

On Windows, use PowerShell.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

In Windows Command Prompt, use `.\.venv\Scripts\activate.bat` for activation.

### Install and run the example

Run both commands in the environment you just activated.

```bash
python -m pip install -r requirements.txt
python -m examples.run
```

The example prints lower and upper transport bounds for sample data. In a new
terminal, return to the repository and repeat the activation command for your
environment. For tests, paper figures, and full experiments, see the
[reproduction guide](docs/REPRODUCING.md).

## Directory guide

```text
certified-kl-robust-ot/
├── README.md                 # Start here
├── docs/
│   ├── REPRODUCING.md         # Commands, workloads, figure and data map
│   └── CODE_GUIDE.md          # Function map and numerical conventions
├── src/                      # Numerical algorithms; flat Python modules
├── examples/                 # Worked examples and simplex illustration (Figure 6)
├── experiments/
│   ├── comparison_scaling/   # Figure 1
│   ├── penalty_calibration/  # Figures 2 and 3
│   ├── synthetic_intervals/  # Figures 7 and 8
│   ├── cifar10_controlled/   # Figure 9 and Table 3
│   ├── cifar10n_human/       # Figure 10 and Table 4
│   ├── solver_scaling/       # Separate support-size benchmark
│   ├── data/                 # Frozen inputs, results, historical provenance
│   ├── common.py             # I/O, integrity and experiment utilities
│   ├── cifar_common.py       # Shared CIFAR run/check/plot procedures
│   └── prepare_features.py   # Optional feature extraction
├── tests/                    # Numerical and workflow regression tests
├── run_all.py                # Check, plot or run all five experiments
├── requirements.txt          # Pinned experiment dependencies
├── pyproject.toml            # Core package and optional dependencies
├── CITATION.cff              # Software citation metadata
├── DATA_LICENSES.md          # Third-party attribution and license scope
└── LICENSE                   # MIT license for contributed code
```

## Use the main function

```python
import numpy as np
from src.lv_certificates import lv_certificate

C = np.array([[0.0, 1.0], [1.0, 0.0]])
a = np.array([0.7, 0.3])
b = np.array([0.3, 0.7])

bounds = lv_certificate(C, a, b, rho_target=0.01, method="lp")
print(bounds["L"], bounds["U"])
```

A zero source or target KL budget fixes that marginal. `bounds["L"]` is the
outer-problem lower endpoint, and `bounds["U"]` is the inner-problem upper
endpoint.
`bounds["inner"]["plan"]` is the reconstructed original-space plan.
For the step-by-step construction and threshold decisions, read
[`examples/run.py`](examples/run.py), then the [code guide](docs/CODE_GUIDE.md).

## Reproduce experiments

With the environment active, run `python run_all.py` to check the saved results
for all five studies. This command performs no new solves.

To try a small fresh computation, run the following commands with a new or
empty output directory. The example uses 25 conditions per synthetic suite.

```bash
python -m experiments.synthetic_intervals.run --action run --limit 25 --blocks 1 --out run_outputs/synthetic_small
python -m experiments.synthetic_intervals.run --action check --data run_outputs/synthetic_small
```

Full commands, expected records and exact figure filenames are in
[REPRODUCING.md](docs/REPRODUCING.md). Full new runs can be expensive.
The 11 unresolved synthetic geometry references remain recorded and are
excluded from accepted-reference scatter comparisons.

Saved timings belong to the historical runs identified by the archive manifests.
New runs record their own source and input hashes, options, and environment.
Compare timings within the same protocol and environment.

## Licenses

The contributed code is MIT licensed. Third-party annotations retain their own
terms, including the CIFAR-10N attribution and CC BY-NC 4.0 statement in
[DATA_LICENSES.md](DATA_LICENSES.md).
