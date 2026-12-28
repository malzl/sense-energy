"""Use exactly the two-hour energy budget in additional national panels."""

from budgeted import *
import budgeted

sys.path.insert(0, str(ROOT.parent / "extended"))
from additional import panels as extended_panel, cc

if __name__ == "__main__":
    configure()
    pipe = cc.pipeline()
    for task in ("neso", "europe"):
        data = extended_panel(task, pipe, with_levels=True)
        for part, (m, h, _, y) in zip(("train", "test"), data):
            np.savez(CACHE / f"chronos_{task}_{part}_x.npz", h=h, y=y)
            m.to_csv(CACHE / f"chronos_{task}_{part}_meta.csv", index=False)
        fit_budget(task, "chronos")
