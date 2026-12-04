# Interval validity experiment

This is one fresh pass over the original paired inputs, using the sharp inner and recentered outer LV approximations. Exact is displayed as the midpoint of its accepted internal numerical bracket. The plot and the validity test do not display a second reference interval.

The design has 4,000 support-size records and 9,000 weight/geometry records, including 1,000 identical cross-suite conditions: 12,000 distinct mathematical conditions. LP-LV and Sinkhorn-LV are compared with the same fresh Exact value. Sinkhorn uses tau=1e-3, at most 5,000 iterations and stopThr=1e-10.

A checkable interval passes when max(L - Exact, Exact - U, 0) <= 2e-7. Reference-unaccepted conditions remain in the data, have no Exact value, and are not counted as interval passes or failures. No archived solver values are used.

| Design | Method | Checkable | Valid | Invalid | Reference unavailable | Solver failures | Maximum raw violation |
|---|---|---:|---:|---:|---:|---:|---:|
| unique | lp | 11989 | 11989 | 0 | 11 | 0 | 0 |
| unique | sinkhorn | 11989 | 11989 | 0 | 11 | 0 | 0 |
| size_scan | lp | 4000 | 4000 | 0 | 0 | 0 | 0 |
| size_scan | sinkhorn | 4000 | 4000 | 0 | 0 | 0 | 0 |
| weight_geometry | lp | 8989 | 8989 | 0 | 11 | 0 | 0 |
| weight_geometry | sinkhorn | 8989 | 8989 | 0 | 11 | 0 | 0 |

All raw file hashes, source hashes, driver hashes, complete shard identities, query order hashes and per-condition frozen input hashes were independently checked. Every suite/method has its full planned count, without duplicate method/condition records.

Saved-plan recomputation: True. Numerical audit checks passed: True. Plan checks cover total mass, nonnegativity, fixed-source equality, LV lower masses, inner KL budgets and agreement with the recorded costs and residuals. Internal accepted Exact gaps are also checked.

Sinkhorn endpoint states distinguish converged from iteration_limit_certified. The latter is a valid numerical certificate and is not classified as a solver failure. Counts appear in summary.json and summary.csv.

Computation used concurrent single-threaded shards to finish the validity study. Its wall/CPU times are not a solver speed benchmark. The 25 radii, weight variants and nested support sizes within a seed are paired conditions, not independent replications.

The CSV contains every planned condition. Missing references and solver/validity failures are listed in failures.csv. Additional grouped summaries by support size, geometry, alpha and uncertainty mode are in summary.csv.

Failure categories:
- exact: reference_unaccepted: 11.
