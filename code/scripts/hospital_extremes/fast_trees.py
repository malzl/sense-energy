"""Prediction with many large LightGBM models: tree by tree for blocks of rows, which keeps each tree in the processor cache.
Same decisions and the same order of sums as Booster.predict; numerical splits only.

Forest([booster, ...]).predict(x) gives an array [row, booster].
"""

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def run(x, root, model, depth, threshold, feature, default_left, child, value, models, block):
    n = len(x)
    out = np.zeros((n, models))
    for b in prange((n + block - 1) // block):
        lo = b * block
        size = min(n, lo + block) - lo
        z = x[lo : lo + size].copy()
        at = np.empty(size, np.int32)
        for t in range(len(root)):
            at[:] = root[t]
            for _ in range(
                depth[t]
            ):  # a leaf points to itself, so all rows take the same number of steps
                for i in range(size):
                    k = at[i]
                    v = z[i, feature[k]]
                    at[i] = child[2 * k + 1 - ((v <= threshold[k]) | ((v != v) & default_left[k]))]
            for i in range(size):
                out[lo + i, model[t]] += value[at[i]]
    return out


class Forest:
    def __init__(self, boosters):
        root, model, depth, nodes = [], [], [], 0
        parts = {k: [] for k in ("threshold", "feature", "default_left", "child", "value")}
        self.no_missing = set()  # inputs without missing values in the estimation period
        for m, b in enumerate(boosters):
            for text in b.model_to_string(num_iteration=-1).split("\nTree=")[1:]:
                f = dict(v.split("=", 1) for v in text.split("\n\n")[0].split("\n")[1:] if "=" in v)
                assert f["num_cat"] == "0" and f.get("is_linear", "0") == "0"
                leaf = np.array(f["leaf_value"].split(), float)
                inner = len(leaf) - 1

                def read(k, kind=float, f=f, inner=inner):
                    return np.array(f[k].split(), kind) if inner else np.empty(0, kind)

                kind, feature = read("decision_type", int), read("split_feature", int)
                missing = (kind >> 2) & 3  # 0 none, 1 zero, 2 NaN
                assert (missing != 1).all() and (kind & 1 == 0).all()
                self.no_missing |= set(feature[missing == 0].tolist())
                child = np.column_stack([read("left_child", int), read("right_child", int)])
                child = np.where(
                    child >= 0, child, inner - 1 - child
                )  # the leaves follow the inner nodes
                level = np.zeros(inner, int)
                for k in range(inner):  # LightGBM numbers a node after its parent
                    c = child[k][child[k] < inner]
                    assert (c > k).all()
                    level[c] = level[k] + 1
                own = np.arange(inner, 2 * inner + 1)
                root.append(nodes)
                model.append(m)
                depth.append(level.max() + 1 if inner else 0)
                parts["threshold"].append(np.r_[read("threshold"), np.full(inner + 1, np.inf)])
                parts["feature"].append(np.r_[feature, np.zeros(inner + 1, int)].astype(np.int32))
                parts["default_left"].append(
                    np.r_[(kind & 2 > 0) & (missing == 2), np.ones(inner + 1, bool)]
                )
                parts["child"].append(
                    (np.vstack([child.reshape(-1, 2), np.column_stack([own, own])]) + nodes)
                    .ravel()
                    .astype(np.int32)
                )
                parts["value"].append(np.r_[np.zeros(inner), leaf])
                nodes += 2 * inner + 1
        self.args = (
            np.array(root),
            np.array(model),
            np.array(depth),
            *(np.concatenate(parts[k]) for k in parts),
            len(boosters),
        )

    def predict(self, x, block=512):
        x = np.array(x, np.float32)
        for k in self.no_missing:
            x[np.isnan(x[:, k]), k] = 0  # as in LightGBM
        return run(x, *self.args, block)
