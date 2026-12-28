"""Verify the released binary assignments or create a separate independent draw."""

import argparse
import json
import secrets
from hashlib import sha256
from pathlib import Path

import numpy as np
from inputs import REGISTERS

CHECKS = Path(__file__).with_name("register_checks.json")


def variants():
    for source, n in [("uci", 1200), ("noaa", 260)]:
        for model, seed in [("tiny", 342), ("mini", 594)]:
            for design in ("scale", "history", "issue"):
                yield f"register_{source}_{model}_{seed}_{design}.npy", n
    yield "register_uci_tiny_1132_scale.npy", 1200
    for design in ("scale", "issue"):
        yield f"register_uci_tiny_718_{design}.npy", 1200
    for seed in range(840, 845):
        yield f"register_uci_tiny_{seed}_issue.npy", 1200
    yield "ttm_register_uci_342_scale.npz", 1200


def check(directory, original=True):
    expected = json.loads(CHECKS.read_text())
    for name, n in variants():
        p = directory / name
        if name.endswith(".npz"):
            with np.load(p, allow_pickle=False) as f:
                bit = f["bit"]
        else:
            bit = np.load(p, allow_pickle=False)
        if bit.shape != (n,) or bit.dtype != np.uint8 or not np.isin(bit, (0, 1)).all():
            raise ValueError(f"Unexpected assignment vector in {name}")
        digest = sha256(p.read_bytes()).hexdigest()
        if original and expected[name] != digest:
            raise ValueError(f"Different assignments for {name}")
        print(name, digest)


def generate(directory):
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, n in variants():
        bits = np.unpackbits(np.frombuffer(secrets.token_bytes((n + 7) // 8), dtype="u1"))[:n]
        with (directory / name).open("xb") as f:
            if name.endswith(".npz"):
                np.savez(f, bit=bits)
            else:
                np.save(f, bits)
    check(directory, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new", type=Path, help="New directory for independent assignments")
    args = parser.parse_args()
    if args.new is not None:
        generate(args.new)
    else:
        check(REGISTERS)
