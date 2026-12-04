"""Run the same action for all five paper experiments.

The default action only checks saved evidence. Fresh computations require
--action run and a new output directory. Individual studies have their own CLI.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

from experiments.common import DATA, fresh_directory, worker_environment

ROOT = Path(__file__).resolve().parent
STUDIES = ["comparison_scaling", "penalty_calibration", "synthetic_intervals",
           "cifar10_controlled", "cifar10n_human"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=["check", "plots", "run"], default="check")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--limit", type=int, help="Partial workload; only for run")
    args = parser.parse_args()
    if args.action == "check":
        if args.out is not None or args.limit is not None:
            parser.error("check is read-only and accepts no --out or --limit")
    else:
        if args.out is None:
            parser.error("plots and run require --out")
    if args.limit is not None:
        if args.action != "run" or args.limit <= 0:
            parser.error("--limit must be positive and is only for run")

    if args.action != "check":
        output = fresh_directory(args.out, DATA)
    environment = worker_environment()
    environment["MPLBACKEND"] = "Agg"
    # A temporary font cache avoids writing into the source or saved data.
    with tempfile.TemporaryDirectory(prefix="lv-plots-") as cache:
        environment["MPLCONFIGDIR"] = cache
        for study in STUDIES:
            if args.action == "plots":
                module = "experiments." + study + ".plot"
                command = [sys.executable, "-m", module, "--out", str(output / study)]
            else:
                module = "experiments." + study + ".run"
                command = [sys.executable, "-m", module, "--action", args.action]
                if args.action == "run":
                    command.extend(["--out", str(output / study)])
                    if args.limit is not None:
                        command.extend(["--limit", str(args.limit)])
            print("Running:", " ".join(command[1:]), flush=True)
            subprocess.run(command, cwd=ROOT, env=environment, check=True)
        if args.action == "plots":
            command = [sys.executable, "-m", "examples.plot_lv_simplex",
                       "--out", str(output / "simplex")]
            subprocess.run(command, cwd=ROOT, env=environment, check=True)


if __name__ == "__main__":
    main()
