"""Generate random assignments separately from initialisation and training order."""

from pathlib import Path
import numpy as np
from hashlib import sha256
import secrets


def prepare(out, configs, panels):
    for source, n in panels:
        for size, seed, design in configs:
            p = out / f"register_{source}_{size}_{seed}_{design}.npy"
            if not p.exists():
                b = np.unpackbits(np.frombuffer(secrets.token_bytes((n + 7) // 8), dtype="u1"))[:n]
                with p.open("xb") as f:
                    np.save(f, b)
            print(p.name, sha256(p.read_bytes()).hexdigest())


if __name__ == "__main__":
    dest = Path(__file__).resolve().parents[4] / "results/experiments/icml_comparison/recall"
    from pairs import pair

    noaa_n = len(pair("noaa")[0])
    prepare(
        dest,
        [
            (m, s, d)
            for m, s in [("tiny", 342), ("mini", 594), ("tiny", 1132)]
            for d in ["scale", "history", "issue"]
        ],
        [("sense", 890), ("uci", 1200), ("noaa", noaa_n)],
    )
