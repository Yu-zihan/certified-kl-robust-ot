"""CIFAR-10N: 10,980 paired human-annotation records.

This file selects the study and its timing schedule. Shared workers and numerical
acceptance checks are in experiments/cifar_common.py; algorithms are in src/.
"""
import argparse
import json
from pathlib import Path

from experiments.common import DATA, fresh_directory
from experiments import cifar_common

STUDY = "human"
SAVED = DATA / STUDY
METHODS = ("full", "screen", "simple", "sharp")
TIMING_BLOCKS = 5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("check", "run", "plots"), default="check")
    parser.add_argument("--data", type=Path, default=SAVED)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--blocks", type=int, default=TIMING_BLOCKS)
    parser.add_argument("--limit", type=int, default=0, help="Partial fresh workload; not a paper result")
    # Internal worker options preserve separate processes and the recorded order.
    parser.add_argument("--worker", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--block", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--annotation", choices=cifar_common.ANNOTATIONS,
                        default="aggre_label", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.limit < 0 or args.blocks < 1:
        parser.error("limit must be nonnegative and blocks must be positive")
    if args.worker:
        cifar_common.worker(STUDY, args.out, args.data, args.block,
                            args.worker, args.annotation, 0)
    elif args.action == "check":
        if args.out is not None or args.limit:
            parser.error("check is read-only and accepts no --out or --limit")
        print(json.dumps(cifar_common.check(STUDY, args.data), indent=2))
    elif args.action == "plots":
        if args.limit:
            parser.error("--limit is only valid with run")
        cifar_common.plot(STUDY, args.data, fresh_directory(args.out, args.data))
    else:
        cifar_common.run(STUDY, args.data, args.out, args.blocks, args.limit)


if __name__ == "__main__":
    main()
