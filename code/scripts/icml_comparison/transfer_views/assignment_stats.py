"""Separate a mean near zero from effects in opposite directions."""

from dual_stats import D, boot, cols, np, record, stats
from target_counts import DOSES, order, origins, split


def collect(src, arm, n):
    samples = []
    for r in range(4):
        kept = withheld = 0
        parts = []
        for i in range(5):
            a, _, c, seed = split(n, r, i)
            ids = order(a, seed, 64)
            pos = origins(ids, seed, arm)
            valid = ids >= 0
            idx = ids[valid].reshape(64, -1)[0]
            is_early = np.zeros(len(a), bool)
            is_early[idx] = pos[valid].reshape(64, -1)[0] == 15
            assert is_early.sum() * 2 == a.sum()
            with np.load(D / "coverage" / f"{src}_{arm}_{r}_{i}.npz") as f:
                loss = f["cr"].astype(float).transpose(1, 0, 2)
                assert np.array_equal(a, f["train"]) and np.array_equal(c, f["test"])
            parts.append((a, is_early, loss))
            withheld += loss * c[:, None, None]
            kept += loss * a[:, None, None] / 3
        agg = np.zeros((n, 4, 4))
        for a, is_early, loss in parts:
            delta = withheld - loss
            signed = delta[:, :, 0] - delta[:, :, 1]
            for j, mask in enumerate((is_early, a & ~is_early)):
                agg[:, :, j] += signed * mask[:, None] / 3
                agg[:, :, 2 + j] += mask[:, None] / 3
        assert np.allclose(agg[:, :, 2:].sum(2), 1)
        np.testing.assert_allclose(
            agg[:, :, :2].sum(2),
            (withheld - kept)[:, :, 0] - (withheld - kept)[:, :, 1],
            atol=1.0e-10,
        )
        samples.append(agg.reshape(n, -1))
    return np.split(np.stack(samples), 4, axis=2)


def main():
    rows = []
    for src in ("sense", "uci"):
        meta, _ = stats(src)
        baseline = {}
        for arm in ("assigned", "alternate"):
            data = collect(src, arm, len(meta[0]))
            for dose, rep in zip(DOSES, data, strict=True):
                x, y, a, b = boot(rep, meta).T
                np.testing.assert_allclose(a + b, 1.0)
                assert np.all(a > 0) and np.all(b > 0)
                early = x / a
                midnight = y / b
                both = (early - midnight) / 2
                result = dict(
                    early_first=early,
                    midnight_first=midnight,
                    mean=x + y,
                    advantage_first=both,
                    spread=early - midnight,
                )
                if arm == "assigned":
                    baseline[dose] = result.copy()
                else:
                    for key in ("mean", "advantage_first", "spread"):
                        result["change_" + key] = result[key] - baseline[dose][key]
                        if dose == 1:
                            np.testing.assert_allclose(result["change_" + key], 0.0)
                record(rows, [src, arm, dose], result)
    cols(rows, "source arm dose", "assignment")


if __name__ == "__main__":
    main()
