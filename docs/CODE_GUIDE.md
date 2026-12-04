# Code guide

Start with [`examples/run.py`](../examples/run.py). It shows radius calibration,
LV sets, the augmented OT construction and threshold decisions using small,
explicit arrays. Core modules are directly under `src/`; experiment entry points
call these modules rather than maintaining a second algorithm implementation.

## Reading order and paper correspondence

| Module | Main purpose | Paper connection |
| --- | --- | --- |
| [`src/kl_radius_calibration.py`](../src/kl_radius_calibration.py) | Sampling and independently audited noise radii | Section 3.1, Proposition 2 |
| [`src/lv_certificates.py`](../src/lv_certificates.py) | LV construction, augmented OT and final interval | Theorem 4, Propositions 5, 8 and 11, equation (14), Algorithm 1 |
| [`src/balanced_ot.py`](../src/balanced_ot.py) | Balanced LP, plan repair and transport utilities | Section 4.3.1, Appendices A.6 and D |
| [`src/sinkhorn_ot.py`](../src/sinkhorn_ot.py) | Sinkhorn potentials, numerical endpoints and plan repair | Section 4.3.2, Proposition 12, Appendix D |
| [`src/numerical_bounds.py`](../src/numerical_bounds.py) | Directed arithmetic and scalar root brackets | Appendix C, Algorithm 3 |
| [`src/screening_bounds.py`](../src/screening_bounds.py) | KL-only, TV and Basic+ screens | Section 5.2.1, Appendix A.7 |
| [`src/compatibility_pipeline.py`](../src/compatibility_pipeline.py) | Ordered screens and direct numerical refinement | Section 5.2, Algorithm 2 |
| [`src/kl_constrained_ot.py`](../src/kl_constrained_ot.py) | Direct KL-constrained numerical reference | Section 5, Appendix D, comparator labeled “Exact” |
| [`src/penalty_calibration.py`](../src/penalty_calibration.py) | Penalized solves and penalty calibration | Figures 2 and 3 |

The source uses ordinary functions, NumPy arrays and dictionaries. CVXPY model
objects are used through CVXPY's own public interface. Import modules as
`src.<module>` from the release root; intra-package imports are relative.

The statistical calibration in Proposition 2 uses independent sampling,
symmetric label corruption, and a prespecified positive lower bound on every
clean class probability. Supply that bound as `min_mass` to
`estimate_kl_radius` when using independent paired-label calibration. Section
5.2.2 instead uses empirical quantiles for CIFAR-10N.

## The LV interval in four steps

1. `lv_balls(nominal, rho)` returns `(inner, outer)`. Each dictionary carries
   `center`, `radius`, coordinate `lower` masses and exact lower-mass metadata.
2. `augmented_cost(C)` appends an auxiliary column of row minima, an auxiliary
   row of column minima and the global minimum in the bottom-right corner.
3. `solve_lv(...)` solves an augmented balanced OT problem for one pair of LV
   sets, returning numerical `lower` and `upper` endpoints and an augmented plan.
4. `lv_certificate(...)` performs both solves, reconstructs original-space plans
   and returns the outer `lower` as `L` and the inner `upper` as `U`.

```python
from src.lv_certificates import lv_balls, lv_certificate

inner, outer = lv_balls(nominal, rho)
result = lv_certificate(C, a, b, rho_source=0.0, rho_target=rho, method="lp")
lower_bound, upper_bound = result["L"], result["U"]
inner_plan = result["inner"]["plan"]
```

Here `nominal`, `rho`, `C`, `a` and `b` are user-supplied inputs, as in the
complete worked example. A zero KL budget fixes that marginal. `inner="sharp"`
uses the sharp same-center construction from Proposition 5. `inner="simple"`
selects the universal construction from Theorem 4 using the retained fraction
`exp(-rho)`. Both choices use the recentered outer construction from
Proposition 8.

Pass the complete `lv_balls` dictionaries into downstream functions. Rebuilding
a ball only from its displayed floating-point radius or `lower` array discards
the exact metadata used for the construction-error budget.

## Backends and numerical endpoints

`method="lp"` selects the balanced LP backend; `method="sinkhorn"` (also `"sh"`)
selects Sinkhorn. The default `method="auto"` uses LP when the full augmented
cost matrix has at most `M_thres=100_000` entries and Sinkhorn above that size.
Sinkhorn defaults are `tau=1e-3`, `max_iter=5000` and `stop_thr=1e-10`.
The stopping residual is not itself an OT objective error bound.

The following details connect the implementation to Appendices C and D.

- **Root brackets and coordinate floors.** Algorithm 3 presents the scalar
  equation in the retained fraction `t`. The implementation in
  `numerical_bounds.py` uses logarithmic coordinates `-log(t)`. Floating-point
  Newton steps propose evaluation points. `Decimal` sign enclosures validate
  bracket updates. An ambiguous sign can leave a wider bracket. The inner
  retained mass is rounded up and the outer coordinate floors are rounded down.
  The augmentation uses the stored floors directly.
- **LP endpoints.** Rowwise shifts of the dual potentials enforce the dual
  cost inequalities using directed arithmetic. For the upper endpoint,
  `balanced_ot.py` evaluates the plan cost outward and budgets at most
  `2 * max(abs(C_aug)) * (row_residual_l1 + column_residual_l1)` for correcting
  the remaining marginal residuals of the stored plan. Here `C_aug` is the
  augmented cost matrix from Proposition 11.
- **Sinkhorn endpoints.** The lower endpoint evaluates the dual in equation
  (18), with explicit outward evaluation of the exponential sum. The upper
  endpoint uses the unregularized cost of the repaired plan with the same
  residual accounting as the LP backend. The solver uses log-domain scaling
  when the shifted cost scale or numerical diagnostics warrant it.
- **Augmented marginal conversion.** `lv_certificates.py` computes the total
  variation distance from each exact augmented marginal to the corresponding
  normalized floating-point solver marginal. It widens both endpoints by the
  sum of these distances times `max(C_aug) - min(C_aug)`. Both the distance
  calculation and the error budget use exact rational arithmetic before the
  final outward conversion.

The numerical LV endpoints apply to the supplied costs and the exactly
normalized values of the supplied floating-point probability vectors. The
returned plan is a floating-point reconstruction that is checked separately
from the endpoint error budget. For extreme inputs with very small positive
masses, that check can raise an error if the reconstruction loses a required
mass.

## Compatibility decisions

```python
from src.compatibility_pipeline import pipeline

decision = pipeline("kl_basic_lv", C, a, b, rho, threshold)
print(decision["decision"], decision["terminal_stage"])
```

The `kl_basic_lv` pipeline tries the KL screen, Basic+ and LV, then calls a
fresh direct reference model if the screens are inconclusive. `"full"` skips
screens. Other method keys are listed in that module's `METHODS` dictionary.
The threshold rule is `L > h` for an alarm and `U <= h` for a compatible
explanation; otherwise the interval is unresolved.

The returned dictionary includes terminal stage, interval, stage timings,
whether Exact was needed, solver-call/retry counts and direct-reference fields.
An admissible low-cost explanation concerns the prescribed uncertainty sets.
Conclusions about the actual clean population additionally require coverage.

The KL-only and Basic+ screens add float64 safety margins to their KL and TV
calculations. The direct conic reference applies status, feasibility and gap
checks with tolerances. These stages provide numerically checked decisions
under the stated tolerances. The directed LV endpoint computation described
above applies specifically to the LV stage.

## Direct reference solves

The direct reference helpers separate model construction from repeated solves:

```python
from src.kl_constrained_ot import build_two_sided_reference, solve_two_sided_reference

model = build_two_sided_reference(C, a, b)
reference = solve_two_sided_reference(model, rho_source, rho_target)
```

Model reuse avoids rebuilding the same conic structure when only the budgets
change. The standard experiment settings add an objective padding of `1e-9`
and require a checked primal–dual gap of at most `2e-7`. The repair routines
check the repaired KL constraints with tolerance `1e-11`.

In the fixed-source case, `dual_lower` reconstructs `v[j] = min_i(C[i, j] - u[i])`
and shifts the potentials to make `min(v) = 0`. For a positive KL multiplier
`lambda`, the scalar shift `t` solves
`sum(b[j] / (v[j] / lambda + t) for observed j) = 1` when an interior root is
needed. The implementation handles zero observed counts in that sum and uses
the row-minimum bound when the multiplier is numerically zero. The two-sided
dual and the primal mixture repairs are implemented in `cone_bounds` and
`feasible_plan` in the same module.

The manuscript's “Exact” reference value is the midpoint of the checked
direct-solve interval. The historical archive retains the 11 unresolved
geometry references. See the [reproduction guide](REPRODUCING.md) for the
full-interval comparison.

## Experiment organization

Each experiment directory contains `run.py` for checks and computation and
`plot.py` for plots. `experiments/common.py` handles shared I/O, protected output
paths, archive integrity, source fingerprints and worker environments.
`experiments/cifar_common.py` shares the two CIFAR experiments' workers,
standalone bounds, summaries and plots. The experiment-specific CIFAR entry
points select the study and timing schedule.

Frozen data live under `experiments/data/`. New results belong in a separate
directory such as `run_outputs/`. Follow [REPRODUCING.md](REPRODUCING.md) for
commands and the mapping from saved records to figures.
