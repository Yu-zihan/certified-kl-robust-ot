"""Small, step-by-step examples of the three contributions in the paper.

Run from the release directory: python -m examples.run
All inputs below are toy arrays. Change these arrays to try your own problem.
"""
import numpy as np

from src.kl_radius_calibration import estimate_kl_radius
from src.lv_certificates import lv_balls, augmented_cost, solve_lv, lv_certificate
from src.compatibility_pipeline import pipeline


def example_calibration():
    """Prepare a KL radius from counts, with an optional independent noise audit."""
    counts = np.array([50, 30, 20])
    sampling_radius = estimate_kl_radius(counts, delta=0.05)
    noisy_radius = estimate_kl_radius(
        counts, delta=0.05, errors=2, calibration_size=100, min_mass=0.10
    )
    print("\nInput preparation: KL radius calibration")
    print("Sampling radius:", sampling_radius)
    print("Sampling and noise radius:", noisy_radius)


def example_lv_sets():
    """Contribution 1: replace a prescribed KL ball by inner and outer LV sets."""
    nominal = np.array([0.50, 0.30, 0.20])
    kl_radius = 0.10
    inner, outer = lv_balls(nominal, kl_radius)
    print("\nContribution 1: LV inner and outer sets")
    print("Inner center:", inner["center"])
    print("Inner radius:", inner["radius"])
    print("Inner lower masses:", inner["lower"])
    print("Outer center:", outer["center"])
    print("Outer radius:", outer["radius"])
    print("Outer lower masses:", outer["lower"])
    # A set contains every probability vector q satisfying q >= lower.
    # KL uses the order KL(nominal || q). Keep the whole returned dictionary.


def example_ot_bounds():
    """Contribution 2: solve two ordinary OT problems to obtain an interval."""
    cost = np.array([[0.0, 1.0, 2.0],
                     [1.0, 0.0, 1.0],
                     [2.0, 1.0, 0.0]])
    source = np.array([0.50, 0.30, 0.20])
    target = np.array([0.20, 0.50, 0.30])
    source_radius = 0.0  # Zero fixes the source marginal.
    target_radius = 0.01

    # Step 1. Build inner and outer sets for both marginals.
    source_inner, source_outer = lv_balls(source, source_radius)
    target_inner, target_outer = lv_balls(target, target_radius)
    # Step 2. Add one auxiliary row and one auxiliary column to the cost.
    extended_cost = augmented_cost(cost)
    # Step 3. Solve the outer and inner balanced OT problems.
    outer = solve_lv(extended_cost, source_outer, target_outer, method="lp")
    inner = solve_lv(extended_cost, source_inner, target_inner, method="lp")
    print("\nContribution 2: OT lower and upper bounds")
    print("Original and augmented shapes:", cost.shape, extended_cost.shape)
    print("Step-by-step interval:", outer["lower"], inner["upper"])

    # The convenience function performs these steps and checks reconstruction.
    bounds = lv_certificate(cost, source, target, rho_target=target_radius, method="lp")
    print("Combined function interval:", bounds["L"], bounds["U"])
    print("Inner plan in the original space:\n", bounds["inner"]["plan"])
    both_sides = lv_certificate(
        cost, source, target, rho_source=0.02, rho_target=target_radius, method="lp"
    )
    print("Two uncertain marginals:", both_sides["L"], both_sides["U"])


def example_compatibility():
    """Contribution 3: screen a threshold query and refine if needed."""
    cost = np.array([[0.0, 1.0, 2.0],
                     [1.0, 0.0, 1.0],
                     [2.0, 1.0, 0.0]])
    source = np.array([0.50, 0.30, 0.20])
    observed = np.array([0.20, 0.50, 0.30])
    kl_radius = 0.01
    print("\nContribution 3: compatibility decisions")
    for threshold in [0.10, 0.28]:
        result = pipeline("kl_basic_lv", cost, source, observed, kl_radius, threshold)
        print("Threshold:", threshold)
        print("Decision:", result["decision"])
        print("Final stage:", result["terminal_stage"])
        if result["exact_needed"]:
            print("Refined interval:", result["exact_lo"], result["exact_hi"])
    # An alarm means the minimum admissible cost exceeds the threshold.
    # A compatible explanation is an admissible low-cost pair. Conclusions
    # about the actual clean distribution additionally require KL coverage.


if __name__ == "__main__":
    example_calibration()
    example_lv_sets()
    example_ot_bounds()
    example_compatibility()
