"""Simulate the forecast-driven ceiling on all eligible SENSE days."""

import argparse

import numpy as np
from evaluate import SCORES, battery, meta, oracle, paths
from panel import RESULT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--groups",
        nargs="+",
        default=["pathfm", "controls", "shuffle", "projection", "rank", "alternatives"],
    )
    args = parser.parse_args()
    src = "sense_full"
    folder = SCORES / src / "decisions"
    folder.mkdir(exist_ok=True, parents=True)
    with np.load(RESULT / "base" / (src + ".npz")) as f:
        y, se = f["y"], f["se"]
        daily = np.sort(f["q"], axis=-1)[:, :, np.argmin(abs(f["levels"] - 0.5))]
    m, _, obs = meta(src)
    np.testing.assert_array_equal(y, obs)
    y = y / se[:, None]
    perfect = y.max(1) - oracle(y)

    def forecasts():
        yield "median", daily[:, None]
        yield from paths(src, "base", args.groups)

    for name, x in forecasts():
        out = folder / (name + ".parquet")
        if out.exists():
            continue
        result = []
        for i in range(0, len(x), 512):
            sl = slice(i, i + 512)
            z = x[sl] / se[sl, None, None]
            result.append(battery(np.ascontiguousarray(z), y[sl]))
        gain = np.concatenate(result)
        assert np.isfinite(gain).all()
        assert (gain >= -1e-8).all() and (gain <= perfect + 1e-8).all()
        scores = m.assign(reduction=gain, perfect=perfect)
        d = scores.groupby("j").mean().mean()
        print(name, 100 * d.reduction / d.perfect, flush=True)
        tmp = out.with_suffix(".tmp")
        scores.to_parquet(tmp, index=False)
        tmp.replace(out)


if __name__ == "__main__":
    main()
