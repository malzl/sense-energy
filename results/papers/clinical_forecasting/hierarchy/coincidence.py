"""Share of trust-days on which separate site peaks exceeded the coincident peak."""

import pandas as pd
from _plots import HERE, SIZES, save, st


def main():
    df = pd.read_csv(HERE / "diversity.csv", dtype={"sites": str})
    df = df[df.sites.isin(SIZES)]
    fig, ax = st.figure(st.WIDE_SHORT)
    fig.subplots_adjust(left=0.108, right=0.982, top=0.966)
    handles, labels = [], []
    for group, (label, color, ls) in SIZES.items():
        d = df[df.sites == group]
        ax.fill_between(d.gap, d.lo, d.hi, color=color, alpha=st.BAND_ALPHA, linewidth=0)
        (line,) = ax.plot(d.gap, d.estimate, color=color, ls=ls, lw=st.LINEWIDTH["primary"])
        handles.append(line)
        labels.append(label + " (" + str(d.trusts.iloc[0]) + " trusts)")
    ax.set_xlim(0, 30.5)
    ax.set_ylim(0, 101)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Days exceeding the gap\n(% of scored days per trust)")
    ax.set_xlabel("Gap between sum of site peaks and coincident peak (% of sum of site peaks)")
    ax.grid(True, axis="y", linewidth=st.GRID_LINEWIDTH, alpha=st.GRID_ALPHA)
    save(fig, ax, "coincidence", df, handles, labels)


if __name__ == "__main__":
    main()
