"""Draw this study's figures from saved measurements; no solver calls."""
import argparse
from pathlib import Path

from experiments.common import DATA, fresh_directory
from experiments.cifar_common import plot as plot_cifar

SAVED = DATA / "controlled"


def plot(source, out):
    plot_cifar("controlled", source, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=SAVED)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(args.data, fresh_directory(args.out, args.data))


if __name__ == "__main__":
    main()
