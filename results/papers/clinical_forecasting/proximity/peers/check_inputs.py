"""Perturb all meter information after selected issue times to verify the forecast inputs."""

from transfer import (
    OUT,
    TEST,
    TRAIN,
    WARM,
    anomaly,
    arrays,
    design,
    load_panel,
    locations,
    np,
    signals,
)


def main():
    a, r = load_panel()
    r = r.sort_values("j")
    day, y, h, t, clock, hol, wk, _ = arrays(a, r)
    ix = np.where(day >= TRAIN)[0]
    n = int((day[ix] < TEST).sum())
    d, mask = locations(r)

    with np.load(OUT / "inputs/temperature_cases_d01.npz") as f:
        assert f["complete"].all()
        np.testing.assert_array_equal(t[day.get_indexer(f["day"]), f["j"]], f["future"])

    def run(y, h):
        ref, z = anomaly(y, h, clock)
        features = signals(z, ix, n, d, mask)
        x, scale, base = design(ix, h, t, ref, hol, wk, day, features["own"])
        return [x, scale, base, *features.values()]

    ref = run(y, h)
    for first in [135, n - WARM, n, n + 136]:
        y1 = y.copy(order="K")
        h1 = h.copy(order="K")
        for b in (y1, h1):
            b[ix[first] - 1, :, 33:] = 999
            b[ix[first] :] = 999
        out = run(y1, h1)
        for lhs, rhs in zip(ref, out, strict=True):
            np.testing.assert_allclose(
                lhs[: first + 1], rhs[: first + 1], equal_nan=False, rtol=0, atol=1e-12
            )
        print("Verified forecast inputs for targets through", day[ix[first]].date(), flush=True)
        del out


if __name__ == "__main__":
    main()
