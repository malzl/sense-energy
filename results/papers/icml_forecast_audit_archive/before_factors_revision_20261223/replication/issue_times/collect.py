"""Bundle complete, verified fold aggregates for both panels, excluding individual observations."""

import argparse
from pathlib import Path

from reproduce import BLOCKS, TABLES, read_runs, validate
from timing_design import SEEDS

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--early", action="store_true")
    p.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    args = p.parse_args()
    if not args.early and set(args.seeds) != set(SEEDS):
        p.error("All three seeds are needed for balanced results.")
    tables = read_runs(args.root, args.early, list(BLOCKS), args.seeds)
    validate(tables, args.early, list(BLOCKS), args.seeds)
    path = TABLES / ("early.csv" if args.early else "balanced.csv")
    TABLES.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tables.to_csv(tmp, index=False)
    tmp.replace(path)
    print(path.name, len(tables), "aggregate rows")
