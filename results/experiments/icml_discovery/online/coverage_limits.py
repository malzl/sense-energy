"""When can a fixed number of target commands cover every relevant period?"""

from robust import HERE, MINIMUM, TARGETS, B, countries, equal, load, np, panel, pd, quota


def additional():
    data = [(m, y) for m, y, *_ in panel(early=False)]
    return pd.concat([m for m, _ in data], ignore_index=True), np.concatenate([y for _, y in data])


def limits():
    rows = []
    for name in ("nhs", "electricity", "entsoe", "additional"):
        if name == "additional":
            m, y = additional()
        elif name == "entsoe":
            m, _, y = countries()
        else:
            m, _, y, *_ = load(name, True)
        samples = {"full": np.ones(len(m), bool)}
        if name == "nhs":
            samples["acute"] = m.acute.to_numpy()
        peak = y.max(1)
        for g in TARGETS:
            k, _ = quota(g)
            target = g / 100.0
            necessary = np.maximum(y - peak[:, None] + target, 0.0)
            demand = necessary.sum(1)
            width = (necessary > 1.0e-12).sum(1)
            success = peak >= target - 1.0e-12
            possible = success & (demand <= B + 1.0e-12)
            guaranteed = success & (demand <= B * MINIMUM + 1.0e-12)
            cover = success & (width <= k)
            assert (guaranteed <= possible).all() and (cover <= guaranteed).all()
            for sample, mask in samples.items():

                def avg(x, mask=mask, m=m):
                    return equal(m[mask], x[mask])

                rows.append(
                    dict(
                        domain=name,
                        sample=sample,
                        target=g,
                        max_slots=k,
                        mean_slots=avg(width),
                        full_delivery_possible=avg(100.0 * possible),
                        guaranteed_possible=avg(100.0 * guaranteed),
                        rank_possible=avg(100.0 * cover),
                    )
                )
        print(name, rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(HERE / "coverage_limits.csv", mode="x", index=False)


if __name__ == "__main__":
    limits()
