"""Chronological replication of the two training schedules with a separate forecast period."""

from pathlib import Path
import numpy as np
from pairs import read
from pairs import DEST
import secrets, hashlib


def ordered(source):
    d = read(source)
    cutoff = (d["ends"][0] + 15) // 48
    # last eligible training target is nine days before the first evaluation date
    days = np.arange(cutoff - 365, cutoff - 8)
    pairs = []
    for j, x in enumerate(d["x"]):
        slots = days[:, None] * 48 + np.arange(-351, 48)
        assert slots.min() > 0
        clean = np.isfinite(x[slots]).all(1)
        allowed = -1
        for day in days[:-14][clean[:-14] & clean[14:]]:
            if day >= allowed:
                pairs.append((j, day))
                allowed = day + 23
    j, day = np.array(pairs).T
    ix = day[:, None] + np.array([0, 14])
    assert ix.max() * 48 + 47 < cutoff * 48 - 351
    raw = d["x"][j[:, None, None], ix[:, :, None] * 48 + np.arange(-351, 48)]
    return raw, d["scale"][j], j, d["g"][j], ix


def later(source):
    d = read(source)
    x = d["x"][d["j"][:, None], d["origin"][:, None] + np.arange(-336, 63)]
    ok = np.isfinite(x).all(1)
    # Evaluation uses two dates per batch row only for computational consistency
    j = d["j"][ok]
    padded = np.concatenate([x[ok], x[ok][-1:]]) if len(j) % 2 else x[ok]
    return padded.reshape(-1, 2, 399), j, d["scale"][j], d["g"][j], d["day"][ok]


def forecast(net, source, design, epoch, data):
    from allocation import get_views, evaluate

    if epoch == 0:
        data["future_j"], data["future_scale"], data["future_group"], data["future_day"] = later(
            source
        )[1:]
    raw, j, scale, g, day = later(source)
    out = []
    for i in range(0, len(raw), 512):
        view = get_views(raw[i : i + 512], design)
        res = evaluate(net, view, np.full(len(view[0]), 100.0))
        out.append(res["cr"].reshape(-1, 2))
    data[f"future_cr_{epoch}"] = np.concatenate(out)[: len(j)] * 100 / scale[:, None]
    return data[f"future_cr_{epoch}"].mean(0)


if __name__ == "__main__":
    for s in ["sense", "uci"]:
        a = ordered(s)
        print(s, len(a[0]), len(set(a[2])), len(later(s)[1]), len(set(later(s)[1])))
        for design in ["scale", "issue", "history"]:
            p = DEST / f"register_{s}_tiny_718_{design}.npy"
            if not p.exists():
                with p.open("xb") as f:
                    np.save(
                        f,
                        np.unpackbits(
                            np.frombuffer(secrets.token_bytes((len(a[0]) + 7) // 8), dtype="u1")
                        )[: len(a[0])],
                    )
            print(p.name, hashlib.sha256(p.read_bytes()).hexdigest())
