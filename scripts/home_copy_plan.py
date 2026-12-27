"""Validate a wrist-view description and produce symbolic placements only."""
import json
import sys
from collections import Counter


def plan(report, palette, *, physical_reference=True):
    """Columns run chair-left to chair-right. Rows run from the table up."""
    if len(set(palette)) != 4 or any(type(c) is not str or not c for c in palette):
        raise ValueError("Provide four distinct color names")
    if type(report) is not dict or set(report) != {"columns", "uncertain"} or report["uncertain"] is not False:
        raise ValueError("Need a certain observation with columns and uncertain fields")
    columns = report["columns"]
    if type(columns) is not list or not 1 <= len(columns) <= 4:
        raise ValueError("Use one to four adjacent columns")
    if any(type(col) is not list or not 1 <= len(col) <= 6 for col in columns):
        raise ValueError("Each column needs one to six supported cubes")
    colors = [c for col in columns for c in col]
    if any(type(c) is not str or c not in palette for c in colors):
        raise ValueError("Unknown color or gap")
    if max(Counter(colors).values()) > (2 if physical_reference else 4):
        raise ValueError("Insufficient cubes to reproduce this reference")
    return [dict(column=i, level=z, color=col[z])
            for z in range(max(map(len, columns)))
            for i, col in enumerate(columns) if z < len(col)]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("palette", nargs=4)
    parser.add_argument("--photo", action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps(plan(json.load(sys.stdin), args.palette, physical_reference=not args.photo), indent=2))
    except ValueError as exc:
        parser.error(str(exc))
