"""One-off quarantine of isolated local forecasts with a changed history."""

import os

import numpy as np
from dispatch import COV, DAILY, SPECS
from grid import PRIV, load, save
from stream import RAM


def main():
    os.umask(0o077)
    a = load("main")
    old = PRIV / "superseded_june"
    with np.load(old / "main.npz") as f:
        for name in ("wall", "utc", "holiday", "ok"):
            np.testing.assert_array_equal(a[name], f[name])
        diff = np.argwhere(a["hist"] != f["hist"])
        np.testing.assert_array_equal(np.isfinite(a["y"]).argmax(0), np.isfinite(f["y"]).argmax(0))
    assert diff.shape == (1, 2)
    root = RAM / "repair"
    root.mkdir(mode=0o700, exist_ok=True)
    assert not (root / "ready").exists()
    save(root / "changes.npz", slots=diff[:, 0], sites=diff[:, 1])
    for key in DAILY:
        if key in COV:
            continue
        _, ctx, _, group = SPECS[key]
        assert group == "local"
        changed = 0
        for src in (RAM / "native" / key).glob("*/[0-9][0-9].npz"):
            b, u = int(src.parent.name), int(src.stem)
            if u % 12 or not b + u - ctx <= diff[0, 0] < b + u:
                continue
            dst = root / key / str(b) / src.name
            dst.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            assert not dst.exists()
            src.rename(dst)
            changed += 1
        print(key, changed, flush=True)
    (root / "ready").touch()


if __name__ == "__main__":
    main()
