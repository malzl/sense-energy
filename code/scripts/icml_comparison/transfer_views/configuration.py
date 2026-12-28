"""Additional comparisons using validation to select checkpoints. Test scores are never selectors."""

from transfer import OUT, ug as grid, np
import pandas as pd
from transfer_estimates import weighted
from grid_summary import metadata


def get_path(src, model, decay, s, i):
    if s == "random":
        return OUT / "random" / f"{model}-{src}-{i}-random-{decay}.npz"
    return grid.pathof(model, src, i, s, decay)


def shared(choices, masks, plans):
    # Optimiser, recording order and training time matched across the specified schedules.
    t = h = 0
    for i, (tr, va, te) in enumerate(masks):
        arr = np.array([choices[p][i][0] for p in plans])
        vals = arr[:, :, 1:, va].mean((0, 3, 4))
        a, b = np.unravel_index(np.argmin(vals), vals.shape)
        assert np.isfinite(vals[a, b])
        v = arr[:, a, 1 + b]
        t += v * tr[None, :, None] / 3
        h += v * te[None, :, None]
    return t, h


def agree(t, h):
    return 100 * np.mean((t[:, 0] > t[:, 1]) == (h[:, 0] > h[:, 1]))


def delta(t, h):
    x = t.mean(0)
    y = h.mean(0)
    return 100 * (x[1] / x[0] - y[1] / y[0])


def process():
    out = []
    policies = []
    pairs = []
    gains = []
    own = []
    contrasts = []
    final = []
    for src in grid.SOURCES:
        winners = np.full((5, 2), np.inf)
        forecasts = {}
        meta = metadata(src)
        for model in grid.MODELS:
            for decay in grid.DECAYS:
                opts = ["early", "all_leads", "late", "sampled", "balanced"]
                if all(get_path(src, model, decay, "random", i).exists() for i in range(5)):
                    opts += ["random"]
                results = {}
                choices = {}
                for arm in opts:
                    choices[arm] = []
                    t = h = l = ta = ha = 0
                    for i, (tr, va, te) in enumerate(meta.masks):
                        with np.load(get_path(src, model, decay, arm, i)) as z:
                            for key, value in [("train", tr), ("val", va), ("test", te)]:
                                np.testing.assert_equal(z[key], value)
                            v = z["cr"].astype(float)
                            f = z["future"].astype(float)
                            choices[arm].append((v, tuple(z["best"])))
                            val = v[:, :, va].mean(2)
                            if model in ["linear", "patch"]:
                                val[:, 0] = np.inf
                            q = np.nanmin(val.mean(2))
                            j, k = z["best"]
                            np.testing.assert_allclose(q, val[j, k].mean(), rtol=1e-6)
                            t += v[j, k] * tr[:, None] / 3
                            h += v[j, k] * te[:, None]
                            l += f / 5
                            if arm in ("early", "all_leads"):
                                u, w = np.unravel_index(np.nanargmin(val[:, :, 0]), val.shape[:2])
                                ta += v[u, w] * tr[:, None] / 3
                                ha += v[u, w] * te[:, None]
                            # Specialisation: compare only the stored per-arm fits.
                            # For a direct baseline require common coverage of leads.
                            allowed = ["late", "all_leads", "sampled", "balanced", "random"]
                            if arm in allowed:
                                for m in [0, 1]:
                                    if arm == "late" and m == 0:
                                        continue
                                    if val[j, k, m] < winners[i, m]:
                                        forecasts[i, m] = (model, decay, arm, f[:, m], val[j, k, m])
                                        winners[i, m] = val[j, k, m]
                    results[arm] = t, h, l
                    if arm in ("early", "all_leads"):
                        own.append(
                            [src, model, decay, arm, delta(t, h), delta(ta, ha), *ha.mean(0)]
                        )
                for arm, (t, h, l) in results.items():
                    e, m = l.mean(0)
                    alt = results["late"][2].mean(0)[1]
                    er, mr = t.mean(0)
                    ew, mw = h.mean(0)
                    out.append(
                        [
                            src,
                            model,
                            decay,
                            arm,
                            e,
                            m,
                            100 * (1 - m / e),
                            100 * (m - alt) / e,
                            delta(t, h),
                            agree(t, h),
                            100 * ((ew - er) - (mw - mr)) / ew,
                            100 * (mw - results["late"][1].mean(0)[1]) / ew,
                        ]
                    )
                for s in ["early", "all_leads"]:
                    t, h, l = results[s]
                    e, m = l.mean(0)
                    policies.append(
                        [
                            src,
                            model,
                            decay,
                            s,
                            delta(t, h),
                            100 * (m - results["late"][2].mean(0)[1]) / e,
                        ]
                    )
                plans = ["early", "balanced"] + (["random"] if "random" in choices else [])
                tr, ho = shared(choices, meta.masks, plans)
                if "random" in plans:

                    def collect(metric, z):
                        lo, hi = np.percentile(z[1:], [2.5, 97.5])
                        contrasts.append([src, model, decay, metric, z[0], lo, hi])

                    z = np.column_stack(
                        [results[q][2] for q in ["early", "late", "sampled", "random", "all_leads"]]
                    )
                    z = np.vstack([z.mean(0), weighted(meta.fg, meta.fd, z)]).T
                    for key, a, b in [
                        ("early", 6, 0),
                        ("late", 7, 3),
                        ("sampled_early", 6, 4),
                        ("sampled_late", 7, 5),
                        ("early63", 6, 8),
                        ("late63", 7, 9),
                    ]:
                        collect(key, 100 * (z[a] / z[b] - 1))
                    agree_rows = np.array(
                        [
                            100.0 * ((x[:, 0] > x[:, 1]) == (y[:, 0] > y[:, 1]))
                            for x, y in zip(tr, ho)
                        ]
                    )
                    z = np.column_stack([*tr, *ho, agree_rows.T])
                    z = np.vstack([z.mean(0), weighted(meta.g, meta.d, z)]).T
                    gaps = 100 * (z[1:6:2] / z[:6:2] - z[7:12:2] / z[6:12:2])
                    for j, name in enumerate(plans):
                        collect("gap_" + name, gaps[j])
                        collect("agree_" + name, z[12 + j])
                    collect("change_abs_gap", abs(gaps[2]) - abs(gaps[0]))
                    collect("change_agreement", z[14] - z[13])
                for k, arm in enumerate(plans):
                    pairs.append(
                        [
                            src,
                            model,
                            decay,
                            len(plans),
                            arm,
                            delta(tr[k], ho[k]),
                            agree(tr[k], ho[k]),
                            (ho[k] - tr[k]).mean(),
                        ]
                    )
        later = []
        for m in [0, 1]:
            for i in range(5):
                model, decay, arm, v, val = forecasts[i, m]
                gains.append([src, i, m, model, decay, arm, val, v.mean()])
            later.append(np.mean([forecasts[i, m][3] for i in range(5)], axis=0))
        data = np.column_stack(later)
        vals = np.vstack([data.mean(0), weighted(meta.fg, meta.fd, data)])
        gain = 100 * (1 - vals[:, 1] / vals[:, 0])
        for name, value in [("early", vals[:, 0]), ("midnight", vals[:, 1]), ("update", gain)]:
            final.append([src, name, value[0], *np.percentile(value[1:], [2.5, 97.5])])
        print(src, vals[0], gain[0], np.percentile(gain[1:], [2.5, 97.5]), flush=True)
    for name, x, keys in [
        ("vs_random", contrasts, "source model decay metric value lo hi"),
        ("selected_by_time", final, "source metric value lo hi"),
        ("policies", policies, "source model decay training gap retrain"),
        (
            "all_models",
            out,
            "source model decay arm early midnight existing retrain gap agree exposure withheld_retrain",
        ),
        ("matched", pairs, "source model decay n_arms arm gap agree gain"),
        ("chosen", gains, "source fold time model decay arm validation later"),
        ("single_time", own, "source model decay arm joint_gap early_gap early_held midnight_held"),
    ]:
        pd.DataFrame(x, columns=keys.split()).to_csv(OUT / (name + ".csv"), index=False)


if __name__ == "__main__":
    process()
