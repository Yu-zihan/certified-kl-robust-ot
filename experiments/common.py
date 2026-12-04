"""Shared file handling, provenance checks, and seeded introductory inputs.

Experiment algorithms stay in their run.py files; this module never runs a study.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments" / "data"
ARCHIVES = DATA  # Older name for DATA, kept for existing imports.
POSITION_KINDS = ("gaussian", "uniform", "student")
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")


def digest(path):
    """Return the SHA-256 hex digest of a file, read in 1 MiB blocks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(1 << 20)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def fresh_directory(path, source):
    """Never write new results or plots into an imported archive."""
    if path is None:
        raise ValueError("This action requires --out pointing to a new empty directory")
    path, source = Path(path).resolve(), Path(source).resolve()
    protected = DATA.resolve()
    if path == source or source in path.parents or path == protected or protected in path.parents:
        raise ValueError("--out must be outside experiments/data and the input directory")
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError("Choose a new empty --out directory")
    path.mkdir(parents=True, exist_ok=True)
    return path


def require_worker_directory(path, study):
    """Internal workers may only write a directory initialized by public run."""
    if path is None:
        raise ValueError("An internal worker requires a fresh run directory")
    path = Path(path).resolve()
    protected = DATA.resolve()
    if path == protected or protected in path.parents or (path / "archive_manifest.json").exists():
        raise ValueError("Workers cannot write imported or protected result archives")
    manifest = path / "run_manifest.json"
    if not manifest.is_file() or json.loads(manifest.read_text()).get("study") != study:
        raise ValueError("Initialize the fresh run with the public --action run entry")
    return path


def check_archive(source):
    """Check imported bytes without interpreting old source hashes as current."""
    source = Path(source)
    manifest_path = source / "archive_manifest.json"
    if not manifest_path.exists():
        return {"imported_files_checked": 0, "measurement_origin": "fresh run"}
    manifest = json.loads(manifest_path.read_text())
    for item in manifest["files"]:
        path = source / item["path"]
        if not path.is_file() or digest(path) != item["sha256"]:
            raise ValueError(f"Changed archived artifact: {path}")
    return {"imported_files_checked": len(manifest["files"]),
            "measurement_origin": "historical; not recomputed by this release"}


def run_manifest(study, source, options):
    """Record exactly which inputs and code a fresh run uses."""
    from importlib.metadata import version
    source = Path(source)
    paths = sorted((ROOT / "src").glob("*.py"))
    paths += sorted((ROOT / "experiments").rglob("*.py"))
    input_paths = list(source.glob("*")) + list((source / "inputs").rglob("*"))
    input_files = {}
    for path in input_paths:
        if path.is_file() and path.suffix in (".npz", ".gz", ".csv"):
            input_files[str(path.relative_to(source))] = digest(path)
    source_files = {}
    for path in paths:
        source_files[str(path.relative_to(ROOT))] = digest(path)
    return {"study": study, "status": "fresh computation", "options": options,
            "input_files": input_files, "source_sha256": source_files,
            "python": sys.version, "platform": platform.platform(),
            "packages": {name: version(name) for name in
                         ("numpy", "scipy", "POT", "pandas", "cvxpy", "clarabel")},
            "threads": 1, "costs_and_observations": "Frozen inputs; no resampling"}


def worker_environment():
    env = os.environ.copy()
    for name in THREAD_VARS:
        env[name] = "1"
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def source_hashes():
    """Fingerprint both the numerical modules and all experiment helpers."""
    hashes = {}
    for directory in (ROOT / "src", ROOT / "experiments"):
        for path in sorted(directory.rglob("*.py")):
            hashes[str(path.relative_to(ROOT))] = digest(path)
    return hashes


def output_directory(path):
    """Reject imported archives for new runs and numerical recovery alike."""
    path = Path(path).resolve()
    protected = DATA.resolve()
    if path == protected or protected in path.parents or (path / "archive_manifest.json").exists():
        raise ValueError("Introduction runs cannot write imported result archives")
    return path


def check_intro(study, source):
    """Verify saved measurements and original cost fingerprints, without solves.

    study is "scaling" or "penalty". Every saved solve must be accepted with a
    primal-dual gap in [0, 2e-7]; the paper archive must hold the full workload.
    """
    source = Path(source)
    archive = source if (source / "archive_manifest.json").is_file() else source.parent
    historical = (archive / "archive_manifest.json").is_file()
    origin = check_archive(archive if historical else source)
    if study == "scaling":
        frame = pd.read_csv(source / "raw.csv")
        records = ((frame, "certified", "gap"),)
        counts = {"scaling_calls": len(frame)}
        expected = {"scaling_calls": 420}
    else:
        frame = pd.read_csv(source / "fixed_penalty_raw.csv")
        fitted = pd.read_csv(source / "calibration_raw.csv")
        records = ((frame, "accepted", "penalty_gap"),
                   (fitted, "calibration_ok", "penalty_gap"))
        counts = {"fixed_penalties": len(frame), "calibrated_penalties": len(fitted)}
        expected = {"fixed_penalties": 800, "calibrated_penalties": 1280}
        if not fitted.exact_certified.all():
            raise ValueError("A calibrated case has an unresolved Exact reference")
    if historical and counts != expected:
        raise ValueError("The supplied introduction workload is incomplete")
    for rows, flag, gap in records:
        if not rows[flag].all() or not np.isfinite(rows[gap]).all():
            raise ValueError("A saved numerical record was not accepted")
        if not rows[gap].between(0, 2e-7).all():
            raise ValueError("A saved primal-dual gap exceeds the stated tolerance")
    for (family, k, seed), rows in frame.groupby(["family", "K", "seed"]):
        path = source / "instances" / f"{family}_K{k}_seed{seed}.npz"
        with np.load(path, allow_pickle=False) as data:
            cost_digest = hashlib.sha256(data["cost"].tobytes()).hexdigest()
        if not (rows.cost_sha256 == cost_digest).all():
            raise ValueError(f"Saved cost fingerprint differs: {path.name}")
    report = origin.copy()
    report.update(counts)
    report["passed"] = True
    return report


def make_weights(n):
    """Return n positive uniform weights that sum to one."""
    if int(n) != n or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    return np.full(int(n), 1.0 / int(n))


def make_positions(rng, n, d=2, kind="gaussian", center=0.0, scale=1.0, df=3):
    """Draw n points in d dimensions with the supplied NumPy generator.

    kind selects Gaussian, uniform-box, or Student-t draws. center is a scalar
    or a length-d vector; scale is the standard multiplier (uniform half-width).
    df applies only to Student-t draws.
    """
    if int(n) != n or n < 0:
        raise ValueError(f"n must be a non-negative integer, got {n!r}")
    if int(d) != d or d < 1:
        raise ValueError(f"d must be a positive integer, got {d!r}")
    n, d = int(n), int(d)

    center = np.asarray(center, dtype=float)
    if center.ndim > 1 or (center.ndim == 1 and center.shape != (d,)):
        raise ValueError(f"center must be a number or a length-{d} array, "
                         f"got shape {center.shape}")
    if not np.isfinite(scale) or scale < 0:
        raise ValueError(f"scale must be >= 0, got {scale!r}")

    if kind == "gaussian":
        return center + scale * rng.normal(size=(n, d))
    if kind == "uniform":
        return center + rng.uniform(-scale, scale, size=(n, d))
    if kind == "student":
        if not np.isfinite(df) or df <= 0:
            raise ValueError(f"df must be > 0, got {df!r}")
        return center + scale * rng.standard_t(df=df, size=(n, d))

    raise ValueError(f"unknown position kind {kind!r}, "
                     f"expected one of {POSITION_KINDS}")


def make_cost(X, Y, scale=None):
    """Squared Euclidean distances: C[i, j] = ||X[i] - Y[j]||^2.

    X and Y have shapes (n, d) and (m, d). scale is an optional positive
    divisor; use the same divisor for every matrix you intend to compare.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    for name, A in (("X", X), ("Y", Y)):
        if A.ndim != 2:
            raise ValueError(f"{name} must be 2-D of shape (k, d), "
                             f"got shape {A.shape}")
        if not np.all(np.isfinite(A)):
            raise ValueError(f"{name} contains NaN or inf")
    if X.shape[1] != Y.shape[1]:
        raise ValueError(f"X and Y must share a dimension, "
                         f"got {X.shape[1]} and {Y.shape[1]}")

    C = np.sum((X[:, None, :] - Y[None, :, :]) ** 2, axis=2)
    if scale is not None:
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"scale must be a finite positive number, got {scale!r}")
        C = C / float(scale)
    return C


def make_instance(family, k, seed, cost_divisor, sample_count):
    """Reuse point prefixes across K and independent streams for each marginal."""
    family_id = ("shifted_gaussian", "gaussian_mixture").index(family)
    rng_x = np.random.default_rng(np.random.SeedSequence([20261001, family_id, seed, 0]))
    rng_y = np.random.default_rng(np.random.SeedSequence([20261001, family_id, seed, 1]))

    if family == "shifted_gaussian":
        x = make_positions(rng_x, sample_count, center=[0., 0.])
        y = make_positions(rng_y, sample_count, center=[2., 2.])
    else:
        centers = np.array([[-1.5, -0.6], [1.3, -0.5], [0., 1.5]])
        theta = np.deg2rad(20.)
        rotation = np.array([[np.cos(theta), -np.sin(theta)],
                             [np.sin(theta), np.cos(theta)]])
        target_centers = centers @ rotation.T + [0.8, 0.6]
        # Draw components before noise, preserving the original random-number order.
        source_labels = rng_x.integers(3, size=sample_count)
        target_labels = rng_y.integers(3, size=sample_count)
        x = centers[source_labels] + make_positions(rng_x, sample_count, scale=.65)
        y = target_centers[target_labels] + make_positions(rng_y, sample_count, scale=.65)

    x, y = x[:k].copy(), y[:k].copy()
    cost = make_cost(x, y, scale=cost_divisor)
    return x, y, cost, make_weights(k), make_weights(k)
