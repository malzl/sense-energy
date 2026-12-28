"""Fixed training on 64 Portuguese series, apply the resulting forecasts on 259 disjoint series."""

from solve import *

sys.path.insert(0, str(ROOT.parent / "online"))
from extra_portugal import panel, source
from probes import NAMES
import scalar
import multiprocessing as mp
from ablations import fitted


def apply(k):
    block = extra[k : k + 8]
    mm = pd.concat([z[0] for z in block], ignore_index=True)
    hh, alt, y = [np.concatenate([z[l] for z in block]) for l in (3, 4, 1)]
    xx, ll, R = blockscore((mm, hh, alt, y), False, False)
    return mm, xx, ll, R


def run():
    global extra
    configure()
    extra = list(panel(raw=source()))
    with mp.get_context("fork").Pool(5) as pool:
        rows = pool.map(apply, list(range(0, len(extra), 8)))
    meta = pd.concat([r[0] for r in rows], ignore_index=True)
    assert (len(meta), meta.j.nunique()) == (94017, 259)
    xt, lt, R = [np.concatenate([r[j] for r in rows]) for j in (1, 2, 3)]
    del extra, rows
    tr, _ = panels("electricity", "archive")
    x, l, Q = blockscore(tr, True, False)
    m = mass(tr[0])
    scale = np.einsum("i,ih->h", m, Q[:, :, 0, 0])
    norm = Q / scale[None, :, None, None]
    static = np.einsum("i,ihjk->hjk", m, norm)
    d = []
    for family, names in FAMILIES.items():
        ind = np.array([PATS.index(n) for n in names])
        A = np.concatenate([static[:3], static[-2:]], 0)[:, ind][:, :, ind]
        M, best = recipes(A)
        cols = np.r_[
            np.arange(21),
            np.arange(21, 21 + 6 * len(PATS)).reshape(2, len(PATS), 3)[:, ind, :].flatten(),
            np.arange(x.shape[1] - 7, x.shape[1]),
        ]
        for key, obj in [("adaptive", norm[:, :3].mean(1)), ("adaptive_EV", norm[:, -2:].mean(1))]:
            M[key] = fitted(x[:, cols], xt[:, cols], obj[:, ind][:, :, ind], m, names)
        scores = {}
        for name, w in M.items():
            w0 = np.zeros((len(meta), len(PATS)))
            w0[:, ind] = w
            p = np.einsum("ij,ihjk,ik->ih", w0, R, w0)
            scores[name] = {
                metric: 100 * p[:, j] for j, metric in enumerate(KEYS + NAMES + ("variogram",))
            }
            scores[name]["scaled_mean"] = (p[:, :3] / scale[None, :3]).mean(1)
            scores[name]["energy_variogram_mean"] = (p[:, -2:] / scale[None, -2:]).mean(1)
        label = {
            "direct": "energy_variogram",
            "fixed": "average",
            "nested": "minimax",
            "separate": "protect",
        }
        tab = comparisons("other_portugal", meta, scores, 14).replace(
            {"method": label, "ref": label}
        )
        tab["skill"] = 100 * (1 - tab["mean"] / tab["ref_mean"])
        tab["family"] = family
        tab["source"] = "transfer"
        d.append(tab)
        print(
            family,
            tab.query(
                'ref=="history" and metric in ("peak","total","ramp","scaled_mean","energy","variogram")'
            )
            .pivot(index="method", columns="metric", values="skill")
            .round(3)
            .to_string(),
            flush=True,
        )
    pd.concat(d, ignore_index=True).to_csv(ROOT / "portugal_transfer.csv", index=False)


if __name__ == "__main__":
    run()
