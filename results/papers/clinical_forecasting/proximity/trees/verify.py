"""Confirm causality of donor features. No input file is written."""

from compare import T, np, transfer


def main():
    a, r = T.load_panel()
    raw = T.load_cases(1)
    c = raw[raw.eligible & raw.split.isin(["train", "validation", "test"])].reset_index(drop=True)
    ref = transfer(a, r, c)
    for split in ("train", "validation", "test"):
        last = np.unique(c.loc[c.split.eq(split), "last"])
        cutoff = last[len(last) // 2]
        changed = dict(a, y=a["y"].copy())
        changed["y"][cutoff + 1 :] = 0.125
        # The target can appear on the next day only. Future outcomes must not
        # affect any features created up to and including the issue under test.
        trial = transfer(changed, r, c[c["last"] <= cutoff])
        before = (c["last"] <= cutoff).to_numpy()
        for key in ref:
            np.testing.assert_array_equal(ref[key][before], trial[key])
        print(split, int(before.sum()), "cases unchanged when all future outcomes are altered")


if __name__ == "__main__":
    main()
