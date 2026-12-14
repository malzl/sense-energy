"""Verify cutoff times, target exclusion and mean score contrasts."""

from compare import HERE, T, networks, np, pd, transfer


def network_summary(roster):
    dist, matrices = networks(roster)
    trust = roster.trust.to_numpy()
    rows = []
    for model, graph in matrices.items():
        target, donor = np.nonzero(graph)
        assert len(target) == 4 * len(roster) and (target != donor).all()
        km = 6371 * dist[target, donor]
        rows.append(
            dict(
                model=model,
                directed_pairs=len(target),
                median_km=np.median(km),
                first_quartile_km=np.quantile(km, 0.25),
                third_quartile_km=np.quantile(km, 0.75),
                same_trust_pairs=int(np.sum(trust[target] == trust[donor])),
            )
        )
    pd.DataFrame(rows).to_csv(HERE / "networks.csv", index=False)


def main():
    a, r = T.load_panel()
    network_summary(r)
    raw = T.load_cases(1)
    c = raw[raw.eligible & raw.split.isin(["train", "validation", "test"])].reset_index(drop=True)
    tr = c[c.split.eq("train") & c.usable]
    val = c[c.split.eq("validation") & c.usable]
    test = c[c.split.eq("test")]
    assert tr.day.max() < val.issue.min().normalize()
    assert val.day.max() < test.issue.min().normalize()
    assert tr.day.max() == pd.Timestamp("2025-03-30")
    assert val.day.max() == pd.Timestamp("2025-05-30")
    assert test.day.min() == pd.Timestamp("2025-06-01")
    ref = transfer(a, r, c)
    assert all(np.isfinite(arr).all() for arr in ref.values())
    for split in ("train", "validation", "test"):
        last = np.unique(c.loc[c.split.eq(split), "last"])
        cutoff = last[len(last) // 2]
        changed = dict(a, y=a["y"].copy(), hist=a["hist"].copy())
        for field in ("y", "hist"):
            changed[field][cutoff + 1 :] = 0.125
        before = (c["last"] <= cutoff).to_numpy()
        trial = transfer(changed, r, c[before])
        for key in ref:
            np.testing.assert_array_equal(ref[key][before], trial[key])
        # Perturb the target alone, leaving neighbouring measurements fixed.
        row = c[c["last"] == cutoff].iloc[:1]
        site = int(row.j.iloc[0])
        changed["hist"][cutoff, site] += 100
        x = transfer(changed, r, row)
        idx = row.index[0]
        assert not np.array_equal(ref["own"][idx], x["own"][0])
        for key in ("geography", "permuted"):
            np.testing.assert_array_equal(ref[key][idx], x[key][0])
        print(split, int(before.sum()), "cases unchanged, target excluded")
    scores = pd.read_csv(HERE / "scores.csv").set_index("model")
    assert set(scores.index) == {"own", "geography", "permuted"}
    assert scores.trees_median.between(1, 200).all()
    assert (
        scores.test_rows.eq(1199016).all()
        and scores.sites.eq(77).all()
        and scores.days.eq(340).all()
    )
    assert scores.train_rows.eq(203745).all() and scores.validation_rows.eq(203933).all()
    contrasts = pd.read_csv(HERE / "contrasts.csv")
    assert len(contrasts) == 3 and contrasts.draws.eq(3999).all()
    for row in contrasts.itertuples():
        np.testing.assert_allclose(
            scores.crps[row.model] - scores.crps[row.reference], row.change, atol=1.0e-10
        )
    print("Scores verified.")


if __name__ == "__main__":
    main()
