"""Full-sample matched forecast comparisons for intraday profiles, no target selection from outcomes."""

from evaluate import *
from temporal_selection import TASKS
import argparse


def fresh(context):
    base = CACHE / f"large_test_{context}"
    n = len(pd.read_csv(S / "local/nhs/test/index.csv")) * 5
    parts = []
    for i in range(0, n, 256):
        a = np.load(base / f"{i:06d}.npy")
        assert a.shape == (min(256, n - i), 3, 25)
        parts.append(a)
    return np.concatenate(parts).reshape(-1, 15, 25)


def models(task, meta, f, contexts):
    yield "issued", f["prior"]
    for src in ("normal", "copula", "mixture"):
        yield src, np.load(CACHE / f"{task}_{src}.npy")
    for src in ("raw", "x"):
        yield "tree_" + src, np.load(CACHE / f"{task}_tree_{src}.npy")
    for mode in MODELS:
        yield mode, np.mean(trained(f, task, mode), 0)
    if task != "electricity":
        yield "transfer", np.mean(trained(f, "electricity", "transport"), 0)
    src = task + ("_replay" if task == "nhs" else "_distinct")
    yield "simulated", np.mean(trained(f, src, "transport"), 0)
    if task == "nhs":
        for c in contexts:
            yield "new_" + str(c), fresh(c)


def stats(q, y):
    results = score(q, y)
    q = np.maximum(np.sort(q, axis=-1), 0)
    c = crps(q, y) * 100
    qq = q.shape[-1]
    # Absolute-valued quantile interval and signed bias to help diagnose coverage and sharpness.
    results["width"] = 100 * (q[:, :, round(0.9 * qq - 0.5)] - q[:, :, round(0.1 * qq - 0.5)]).mean(
        1
    )
    results["bias"] = 100 * (np.median(q, axis=-1) - y).mean(1)
    for k, o in enumerate(ORIGINS):
        results[f"issue_{o}"] = c[:, 3 * k : 3 * k + 3].mean(1)
    return results


def run(task, contexts):
    meta, f = dataset(task, "test")
    d = {name: stats(p, f["target"]) for name, p in models(task, meta, f, contexts)}
    refs = ["issued", "tree_x", "residual", "transport", "copula", "simulated"]
    if task == "nhs":
        refs.extend(["new_" + str(c) for c in contexts])
    out = f"scores/{task}_matched.csv"
    tab = summarize(task, meta, d, out, refs)
    print(
        task,
        tab.query('ref=="issued" and metric=="crps"')[["method", "mean", "negative"]]
        .round(4)
        .to_string(index=False),
        flush=True,
    )
    if task == "nhs":
        for label, idx in [("acute", meta.acute), ("nonacute", ~meta.acute)]:
            sample = {name: {k: v[idx] for k, v in vals.items()} for name, vals in d.items()}
            summarize(task, meta[idx], sample, f"scores/{task}_{label}.csv", refs)
    return tab


if __name__ == "__main__":
    configure()
    p = argparse.ArgumentParser()
    p.add_argument("tasks", nargs="+", choices=TASKS)
    p.add_argument("--contexts", nargs="*", type=int, default=[])
    args = p.parse_args()
    for task in args.tasks:
        run(task, args.contexts)
