# Reproducing the experiments

Run commands from the repository folder after completing the
[Quick start](../README.md#quick-start). The commands use the Python in `.venv`.
On Windows, replace `.venv/bin/python` with `.\.venv\Scripts\python.exe` and
combine continued commands into one line without the trailing `\` characters.

Run the test suite with `.venv/bin/python -m unittest discover -s tests -v`. The saved
experiment workflows use the frozen inputs and require no image or model
download.

For the core library alone, `.venv/bin/python -m pip install -e .` installs NumPy, SciPy
and POT on Python 3.10 or newer. Add the `reference` extra with
`.venv/bin/python -m pip install -e '.[reference]'` for direct KL reference solves. The
wheel contains the `src` core package. Run the experiment commands from this
complete source distribution to access the experiment scripts and frozen data.

## Three workflows

| Workflow | Command pattern | What it does |
| --- | --- | --- |
| Saved-result check | `.venv/bin/python run_all.py` | Reads saved inputs, results, tolerances and hashes; performs no new optimization solves |
| Plot regeneration | `.venv/bin/python run_all.py --action plots --out run_outputs/paper_plots` | Draws experimental figures from saved results and recomputes the small simplex illustration |
| Fresh computation | `.venv/bin/python run_all.py --action run --out run_outputs/all_new` | Runs the current numerical implementation on the experiment workloads |

Fresh computation and plotting require a new or empty output directory. Keep
new output under `run_outputs/`, which is ignored by Git. The experiment entry
points protect `experiments/data/` and reject writing new results there.
Choose a new output path for each run; the commands do not resume a populated
directory automatically.

## Paper-to-code and figure map

Numbering follows the manuscript *Certified Bounds for KL-Constrained Robust
Optimal Transport via ϵ-Contamination Sets*. Some plot basenames reflect
earlier figure numbers.

| Paper item | Entry point | Saved data | Main plot basename |
| --- | --- | --- | --- |
| Figure 1: cumulative runtime versus target count | `experiments.comparison_scaling` | `experiments/data/intro/comparison_scaling/` | `figure_solver_scaling.pdf` |
| Figure 2: fixed penalties and realized budgets | `experiments.penalty_calibration` | `experiments/data/intro/penalty/` | `figure_fixed_penalty_realized_budgets.pdf` |
| Figure 3: calibrated penalties | `experiments.penalty_calibration` | Same as Figure 2 | `figure_calibrated_penalties.pdf` |
| Figure 6: simplex geometry | `examples.plot_lv_simplex` | Toy geometry specified in that module | `figure_kl_inner_outers_3panels.pdf` |
| Figure 7: synthetic intervals | `experiments.synthetic_intervals` | `experiments/data/synthetic/` | `figure_certificate_comparison` |
| Figure 8: synthetic validity | `experiments.synthetic_intervals` | Same as Figure 7 | `figure_validity_all_instances` |
| Figure 9 and Table 3: controlled CIFAR-10 | `experiments.cifar10_controlled` | `experiments/data/controlled/` | `figure_7_decisions` |
| Figure 10 and Table 4: CIFAR-10N | `experiments.cifar10n_human` | `experiments/data/human/` | `figure_cifar10n_validation` |
| Supplemental timing versus support size | `experiments.solver_scaling` | `experiments/data/intro/scaling/` | `figure_solver_scaling.pdf` |

The synthetic and CIFAR plot basenames are produced in PDF, SVG and PNG.
The CIFAR plot procedures also export summary CSVs. For Table 3, use the
controlled study's archived `analysis/runtime_blocks.csv` for paired times and
direct solve counts. For Table 4, use `quality.csv` produced by the CIFAR-10N
plot command for covered batch counts and counts of strata with zero coverage.
Figures 4 and 5 are schematic illustrations. Tables 1 and 2 summarize the
formulations and LV radius constructions. These items have no experimental
regeneration entry point in this distribution.

## Check the saved evidence

```bash
.venv/bin/python run_all.py
```

This runs the five paper experiment checkers. They validate saved records and
historical archive manifests. The separate support-size benchmark has its own
check command below.

Individual studies can be checked separately:

```bash
.venv/bin/python -m experiments.comparison_scaling.run --action check
.venv/bin/python -m experiments.solver_scaling.run --action check
.venv/bin/python -m experiments.penalty_calibration.run --action check
.venv/bin/python -m experiments.synthetic_intervals.run --action check
.venv/bin/python -m experiments.cifar10_controlled.run --action check
.venv/bin/python -m experiments.cifar10n_human.run --action check
```

The frozen workloads contain:

| Study | Saved workload |
| --- | --- |
| Cumulative runtime versus target count | 3,000 solver-call records |
| Supplemental timing versus support size | 420 solver-call records |
| Penalty calibration | 800 fixed-penalty and 1,280 calibrated-penalty records |
| Synthetic intervals | 4,000 size-scan and 9,000 geometry conditions |
| Controlled CIFAR-10 | 44,000 batches; three paired timing blocks |
| CIFAR-10N | 10,980 annotation/batch cases; five paired timing blocks |

### Details recorded in the historical archives

- Figure 1 fixes the support sizes at `n = m = 160`. For each family and seed,
  each of the three methods solves one fixed source against 100 targets. The
  cumulative times sum the first `N` recorded calls for each seed. The plot
  shows medians and interquartile ranges across the five seeds. Its main ratios
  compare ROT through CVXPY with ordinary OT through POT. The [verification
  record](../experiments/data/intro/comparison_scaling/verification.json) also
  reports ratios when both formulations use CVXPY.
- Figures 2 and 3 use shared fixed penalties and separately calibrated source
  and target penalties, respectively. The [penalty archive](../experiments/data/intro/penalty/summary.csv)
  reports errors, solve counts, active-constraint diagnostics, and accepted
  solves by budget. Each of the four equal-budget settings plotted in Figure 3
  has 160 successful calibrations. The achieved source and target KL values
  and individual solver attempts are retained in `calibration_raw.csv` and
  `penalty_solves/` under the same archive directory.
- For Figures 7 and 8, both LP and Sinkhorn intervals contain both recorded
  reference endpoints for all 4,000 accepted size-scan cases and all 8,989
  accepted geometry cases. The [condition records](../experiments/data/synthetic/conditions.csv.gz)
  retain the endpoints and acceptance flags, including the 11 unresolved
  geometry references. Figure 8 shows the accepted cases using LP endpoints
  and the midpoint of each checked direct reference interval.
- For CIFAR-10N, the held-out clean-null validation batches use multinomial
  class counts. The test batches use fixed clean class counts. The threshold
  pools [300 validation costs](../experiments/data/human/input_audit/validation_threshold.csv),
  100 for each of `N = 100, 500, 1000`. The 95th percentile with NumPy's
  `method="higher"` reproduces `h = 0.01139140189827728`. The same percentile
  convention reproduces the nine [saved radii](../experiments/data/human/radii.csv)
  from the [calibration discrepancies](../experiments/data/human/calibration_kl.csv.gz).
  Each annotation and sample size pools 2,440 calibration batches, 40 for
  each of the 61 clean compositions. Figure 10(a) pools 600 clean-shifted
  vertex-mixture batches per annotation and shift strength, 200 at each
  sample size.

## Regenerate plots

```bash
.venv/bin/python run_all.py --action plots --out run_outputs/paper_plots
```

This creates one subdirectory per experiment and a `simplex/` directory.
For a single experiment, use its dedicated plotting entry point:

```bash
.venv/bin/python -m experiments.comparison_scaling.plot \
  --data experiments/data/intro/comparison_scaling \
  --out run_outputs/comparison_plots
.venv/bin/python -m experiments.synthetic_intervals.plot --out run_outputs/synthetic_plots
.venv/bin/python -m examples.plot_lv_simplex --out run_outputs/simplex
```

Replace `synthetic_intervals` with another experiment name from the table to
plot it independently. Add `--data <directory>` to plot an alternative complete
result directory. Historical plots use the saved measurements.

## Run a small new experiment

These commands check the computation workflow with partial workloads:

```bash
.venv/bin/python -m experiments.comparison_scaling.run --action run \
  --limit 1 --out run_outputs/comparison_small

.venv/bin/python -m experiments.solver_scaling.run --action run \
  --limit 1 --out run_outputs/scaling_small

.venv/bin/python -m experiments.penalty_calibration.run --action run \
  --limit 1 --out run_outputs/penalty_small

.venv/bin/python -m experiments.synthetic_intervals.run --action run \
  --limit 25 --blocks 1 --out run_outputs/synthetic_small

.venv/bin/python -m experiments.cifar10_controlled.run --action run \
  --limit 10 --blocks 1 --out run_outputs/controlled_small

.venv/bin/python -m experiments.cifar10n_human.run --action run \
  --limit 10 --blocks 1 --out run_outputs/human_small
```

`--limit` selects a partial workload for the cumulative timing study, the first
size and a limited number of seeds for the support-size and penalty studies,
conditions per suite for synthetic intervals, and a limited input workload for
CIFAR. `--blocks` changes timing repetitions for synthetic and CIFAR experiments.
See each entry point's `--help` for the exact options. The paper uses the full
workloads.

Check and plot a completed new run with the same experiment's entry points:

```bash
.venv/bin/python -m experiments.synthetic_intervals.run --action check \
  --data run_outputs/synthetic_small
.venv/bin/python -m experiments.synthetic_intervals.plot \
  --data run_outputs/synthetic_small --out run_outputs/synthetic_small_plots
```

New computations save study-specific configuration and results. The synthetic
and CIFAR studies write `run_manifest.json` and `completion.json`. The timing
comparison writes `config.json`, `environment.json`, and `completion.json`.
The penalty study writes `config.json` and records the instance count and
elapsed time in `run.json`. Solver acceptance checks also apply to small runs.
An inconclusive or rejected reference can stop a workflow or remain unresolved
according to the study's protocol.

## Run the full workload

```bash
.venv/bin/python run_all.py --action run --out run_outputs/all_new
```

This invokes the five paper study modules with their default workloads. The
timing benchmark and conic reference solves can take considerable time. To run
one full study, use its own module.

```bash
.venv/bin/python -m experiments.synthetic_intervals.run --action run \
  --out run_outputs/synthetic_full
```

Synthetic and CIFAR runs reuse the supplied frozen observations and geometry;
their `--data` option can select an alternative compatible input directory.
Scaling and penalty runs generate their design from their fixed seeds and do
not accept an alternative data source for fresh computation.

Worker processes preserve the configured method rotations, warm-up conventions
and single-thread environment. Timings obtained now describe this code and the
current machine. Saved archive paths, source hashes and environments describe
the historical producing runs; they are not replaced by current measurements.

## Optional feature extraction

Frozen-input checks, plots and numerical experiments need no original image
download, pretrained checkpoint, training or feature-cache generation.
To extract new caches separately, install the optional feature dependencies and
inspect the command before running:

```bash
.venv/bin/python -m pip install -e '.[features]'
.venv/bin/python -m experiments.prepare_features --help
```

The extractor requires a data root and an empty output directory. Downloads are
enabled only by `--download`. It writes train/test feature caches and provenance;
it does not rebuild every archived paper geometry. Rebuilding the controlled
centroids also requires their recorded reference image IDs, and floating-point
encoder results can vary across software and hardware.

## Data attribution

The frozen data include third-party human annotation arrays. Read
[DATA_LICENSES.md](../DATA_LICENSES.md) before redistributing or reusing them.
The code's MIT license does not replace third-party dataset terms.
