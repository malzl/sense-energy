"""Differences in training gain near multiples of the patch stride."""

from draw import OUT, BLUE, TEAL, RUST, GRAY, INK, plt, pd, np, save, key, SRC


def draw():
    curves = pd.read_csv(OUT / "distance.csv")
    data = pd.read_csv(OUT / "contrasts.csv")
    cols = [
        ("lead", BLUE, "-", "Both positions change"),
        ("clock", RUST, "--", "Fixed target position"),
        ("aligned", TEAL, "-", "Both positions fixed"),
    ]
    fig, axs = plt.subplots(2, 2, figsize=(8.25, 4.7))
    for j, s in enumerate(["sense", "uci"]):
        ax = axs[0, j]
        ax.set_title("ab"[j] + "    " + SRC[s] + "   ·   Chronos-Bolt Tiny", loc="left")
        for mode, c, ls, label in cols:
            z = curves.query('source==@s and model=="bolt" and mode==@mode and distance <=32')
            ax.plot(z.distance, z.share * 100, c=c, ls=ls, lw=1.5)
        ax.set_ylim(-3, 110)
        ax.set_xticks(np.arange(0, 33, 8))
        ax.set_xlim(-0.4, 32.4)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Difference in issue times (readings)")
        if not j:
            ax.set_ylabel("Gain retained (%)")
        ax = axs[1, j]
        ax.set_title("cd"[j] + "    " + SRC[s] + "   ·   Patch models", loc="left")
        for off, (m, c, lab) in enumerate(
            [
                ("stride8", BLUE, "Stride 8"),
                ("stride16", RUST, "Stride 16"),
                ("linear", GRAY, "Linear"),
            ]
        ):
            z = data.query(
                'source==@s and mode=="clock" and model==@m and metric=="bump" and distance in [8,16,24,32]'
            )
            v = z.value.to_numpy()
            ax.errorbar(
                z.distance + (off - 1) * 1.25,
                v,
                np.array([v - z.lo.to_numpy(), z.hi.to_numpy() - v]),
                label=lab,
                color=c,
                capsize=2,
                fmt="o",
                ms=4,
                lw=1.25,
            )
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_xticks([8, 16, 24, 32])
        ax.set_xlim(4, 36)
        if not j:
            ax.set_ylabel("Local change in gain")
        ax.set_xlabel("Difference in issue times (readings)")
    handles, labels = axs[1, 1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=3,
        loc="lower center",
        frameon=False,
        bbox_to_anchor=(0.52, -0.09),
        columnspacing=2,
    )
    key(fig, [(d, c, ls) for _, c, ls, d in cols], 3, 1.04)
    fig.subplots_adjust(hspace=0.68, wspace=0.24, left=0.10, right=0.98, top=0.88, bottom=0.105)
    save(fig, "offsets")


if __name__ == "__main__":
    draw()
