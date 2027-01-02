"""Check a fresh stateless continuation at one or more saved control boundaries."""

import argparse
from pathlib import Path

from evidence import dumps
from invariance import check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path, help="Absolute path to a saved pose trace")
    p.add_argument("controls", nargs="+", type=int, help="Zero-based pre-action indices")
    args = p.parse_args()
    for index in args.controls:
        print(dumps(check(args.trace, index)))


if __name__ == "__main__":
    main()
