# LV certificates for KL robust optimal transport

Code accompanying *Certified Bounds for KL-Constrained Robust Optimal Transport
via ϵ-Contamination Sets*. Software version: **0.5.0**.

The implementation constructs linear vacuous (LV) inner and outer approximations
of reverse-KL ambiguity sets, computes lower and upper transport bounds using
augmented balanced OT, and uses these bounds to screen compatibility decisions.
Throughout the code, KL is oriented as `KL(nominal || candidate)`.

This distribution contains the numerical source, examples, experiment drivers,
tests, and frozen inputs and results. The [reproduction guide](docs/REPRODUCING.md)
maps the experiment outputs to the manuscript and identifies the historical
records used for comparison.

## Quick start

Run all commands from this directory. Use Python 3.11 or newer for the pinned
experiment dependencies in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Try the small worked examples.
python -m examples.run

# Run the numerical and entry-point tests.
python -m unittest discover -s tests -v

# Check all five saved experiment archives without new optimization solves.
python run_all.py

# Generate the paper experiment plots and the simplex illustration.
python run_all.py --action plots --out run_outputs/paper_plots
```

On Windows, activate the environment with `.venv\Scripts\activate`.
The saved-input workflows require no image or model download.

For the core library alone, `python -m pip install -e .` installs NumPy, SciPy
and POT; its package metadata permits Python 3.10 or newer. Direct KL reference
solves additionally need `python -m pip install -e '.[reference]'`.
For the complete experiments and plotting, use the pinned requirements above.
The installable wheel contains the `src` core package. Run experiment commands
from this complete source distribution, which also includes the frozen data,
examples and tests.

## Directory guide

```text
lv-paper-release/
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

Each study has separate `run.py` and `plot.py` entry points. Their default
`check` action reads the saved archive. Fresh computation requires `--action
run` and a separate, empty `--out` directory:

```bash
# Small workflow check; this is a partial workload, not a paper result.
python -m experiments.synthetic_intervals.run --action run \
  --limit 25 --blocks 1 --out run_outputs/synthetic_small

# Check the newly computed results.
python -m experiments.synthetic_intervals.run --action check \
  --data run_outputs/synthetic_small
```

Full commands, expected records and exact figure filenames are in
[REPRODUCING.md](docs/REPRODUCING.md). Full new runs can be expensive.
The 11 unresolved synthetic geometry references remain recorded and are
excluded from accepted-reference scatter comparisons.

Saved timings belong to the historical runs identified by the archive manifests.
New runs record their own source and input hashes, options, and environment.
Compare timings within the same protocol and environment.

## Citation and licenses

Use [CITATION.cff](CITATION.cff) for the existing software citation metadata.
The contributed code is MIT licensed. Third-party annotations retain their own
terms, including the CIFAR-10N attribution and CC BY-NC 4.0 statement in
[DATA_LICENSES.md](DATA_LICENSES.md).
