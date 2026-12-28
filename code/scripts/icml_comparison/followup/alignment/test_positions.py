"""CPU checks for time alignment, data exclusion and four-way allocation."""
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

import bolt


PANELS = {"sense": (403, 72, 19950, 77), "uci": (480, 80, 27760, 80)}


def test_no_future_and_correct_positions():
    x = np.arange(2 * 399, dtype=np.float32).reshape(2, 399)
    assert bolt.TIMES == ("16:30", "17:00", "20:00", "00:00")
    np.testing.assert_array_equal(bolt.SLOTS, [0, 1, 7, 15])
    assert set(bolt.MODES) == {"issue_lead", "target_lead", "issue_clock", "target_clock"}
    for mode in bolt.MODES:
        inputs, offsets = bolt.layout(x, mode)
        for k, available in enumerate((336, 337, 343, 351)):
            # An arbitrary change in every reading from the issue time on must
            # leave this forecast input unchanged, including its missing values.
            changed = x.copy()
            changed[:, available:] += 1e4
            np.testing.assert_array_equal(bolt.layout(changed, mode)[0][:, k], inputs[:, k])
            missing = 351 - available
            left = missing if mode.startswith("issue") else 0
            expected = np.full((2, 351), np.nan)
            expected[:, left:left + available] = x[:, :available]
            np.testing.assert_array_equal(inputs[:, k], expected)
            start = available if mode.endswith("lead") else 351
            assert offsets[k] >= 0 and offsets[k] + 48 <= 64
            np.testing.assert_array_equal(start + offsets[k] + np.arange(48), np.arange(351, 399))


def test_target_and_crps(monkeypatch):
    # Route tensor construction to the CPU and use predetermined deciles.
    # No checkpoint or accelerator is needed.
    class Cpu:
        float32 = torch.float32
        bfloat16 = torch.bfloat16
        stack = torch.stack
        cat = torch.cat

        @staticmethod
        def as_tensor(a, device, **kwargs):
            return torch.as_tensor(a, device="cpu", **kwargs)

        tensor = as_tensor

        @staticmethod
        def autocast(*args, **kwargs):
            return nullcontext()

    monkeypatch.setattr(bolt, "torch", Cpu)
    x = np.arange(3 * 399, dtype=np.float32).reshape(3, 399)
    x[0, :336] = 0.
    scales = np.array([3, 5, 7])
    levels = np.arange(-4, 5, dtype=np.float32)
    weights = np.array([.15] + [.10] * 7 + [.15])
    # Independent evaluation of E|X-y| - E|X-X'|/2.
    loss = np.abs(levels) @ weights - .5 * weights @ np.abs(np.subtract.outer(levels, levels)) @ weights
    for mode in bolt.MODES:
        ds = bolt.data((x, scales, np.arange(3)), mode)
        np.testing.assert_array_equal(ds[1], x[:, 351:])
        np.testing.assert_allclose(ds[2], np.maximum(x[:, :336].astype(float).std(1), 1e-4))
        # Supply one forecast array for each issue time. Its median equals
        # the observation only at the correct output index.
        forecasts = []
        for n in (336, 337, 343, 351):
            start = n if mode.endswith("lead") else 351
            first = x[:, 351, None, None] + start - 351
            forecasts.append(torch.as_tensor(first + levels[None, :, None] + np.arange(64)))

        class Fixed:
            def eval(self):
                return self

            def __call__(self, context):
                return SimpleNamespace(quantile_preds=forecasts.pop(0))

        expected = np.repeat((100 * loss / scales)[:, None], 4, axis=1)
        np.testing.assert_allclose(bolt.score(Fixed(), ds), expected, atol=4e-4)


def test_allocation():
    for blocks, *_ in PANELS.values():
        for seed in range(3):
            assigned, folds = bolt.assign(4 * blocks, seed)
            np.testing.assert_array_equal(np.sort(assigned.reshape(-1, 4), axis=1),
                                          np.tile(np.arange(4), (blocks, 1)))
            assert np.all(np.ptp(folds.reshape(-1, 4), axis=1) == 0)
            assert np.ptp(np.bincount(folds)) <= 4
            for h in range(4):
                for select in (folds == h, folds != h):
                    assert select.any() and np.ptp(np.bincount(assigned[select], minlength=4)) == 0


@pytest.mark.parametrize("source", PANELS)
def test_panel_boundaries(source):
    path = bolt.ROOT / "results/experiments/icml_comparison/overlap" / f"{source}.npz"
    if not path.is_file():
        pytest.skip(f"Requires local {source} panel")
    (x, scale, day), (future, fs, fd) = bolt.sample(source)
    blocks, sites, later, all_sites = PANELS[source]
    assert x.shape == (4 * blocks, 399) and future.shape == (later, 399)
    assert day.max() * 48 + 47 < fd.min() * 48 - 351
    with np.load(path) as panel:
        raw = panel["x"]
        # The fixed scales are unique in these snapshots. Match them back to
        # series only in memory to check the window boundaries independently.
        mapping = {s: j for j, s in enumerate(panel["scale"])}
        assert len(mapping) == all_sites
        index = np.array([mapping[s] for s in scale])
        assert len(np.unique(index)) == sites
        assert np.all(np.ptp(index.reshape(-1, 4), axis=1) == 0)
        assert np.all(np.ptp(panel["dow"][day].reshape(-1, 4), axis=1) == 0)
        for j in np.unique(index):
            assert (np.diff(np.sort(day[index == j])) * 48 >= 399).all()
        for rows, denom, days in ((x, scale, day), (future, fs, fd)):
            idx = np.array([mapping[s] for s in denom])
            for i in range(0, len(rows), 512):
                sl = slice(i, i + 512)
                expected = raw[idx[sl, None], 48 * days[sl, None] + np.arange(-351, 48)]
                assert np.isfinite(expected).all() and np.array_equal(rows[sl], expected)


def test_completed_runs():
    paths = sorted(bolt.OUT.glob("*_*_*_[0-9]*.csv"))
    if not paths:
        pytest.skip("No saved four-way results available")
    for path in paths:
        d = pd.read_csv(path)
        # Later scores are per fit and evaluation time. They are repeated
        # over assignments and reuse status, not independent observations.
        source = d.source.iloc[0]
        assigned, folds = bolt.assign(4 * PANELS[source][0], int(d.seed.iloc[0]))
        assert len(d) == 4 * len(bolt.STEPS) * 2 * 16
        assert not d.duplicated(["fold", "epoch", "used", "assigned", "evaluated"]).any()
        assert np.isfinite(d.crps).all() and (d.crps >= 0).all()
        assert (d.later.notna() == (d.epoch == max(bolt.STEPS))).all()
        assert (d[d.later.notna()].groupby(["fold", "evaluated"]).later.nunique() == 1).all()
        for (h, used), g in d.groupby(["fold", "used"]):
            select = (folds != h) == used
            np.testing.assert_array_equal(g.n, np.bincount(assigned[select])[0])

def test_unequal_training_shares():
    from early import reassign
    for blocks,_,_,_ in PANELS.values():
        for seed in range(3):
            z,fold=bolt.assign(4*blocks,seed)
            a,f=reassign(4*blocks,seed)
            np.testing.assert_array_equal(fold,f)
            assert np.all((z==a)|(a==0))
            changed=(z!=a).reshape(-1,4).sum(axis=1)
            assert set(changed)=={0,3}
            for h in range(4):
                t=a[f!=h]
                np.testing.assert_allclose(np.bincount(t)/len(t),[.7,.1,.1,.1],atol=.005)
                assert np.ptp(np.bincount(t)[1:])==0

def test_time_contrast():
    from bolt_figure import calculate
    cells=pd.read_csv(bolt.OUT.parent/'bolt_cells.csv')
    effects=calculate(cells)
    d=pd.read_csv(bolt.OUT.parent/'bolt_rates.csv')
    sel=d.query("mode in ['target_clock','issue_lead'] and epoch==16")
    assert len(sel)==12
    scores=sel.groupby(['source','mode']).gap.mean().unstack()
    pct=100*(1-scores.target_clock/scores.issue_lead)
    np.testing.assert_allclose(pct.loc[['sense','uci']],[78.31,80.82],atol=.02)
    for (s,m,e),g in cells.groupby(['source','mode','epoch']):
        b=g.pivot(index='assigned',columns='evaluated',values='benefit')
        assert len(g)==16
        diagonal=g.assigned==g.evaluated
        actual=g.benefit[diagonal].mean()-g.benefit[~diagonal].mean()
        r=effects[(effects.source==s)&(effects['mode']==m)&(effects.epoch==e)]
        np.testing.assert_allclose(actual,r.difference)
        double=max(abs(b.iloc[i,j]-b.iloc[i,k]-b.iloc[l,j]+b.iloc[l,k]) for i,j,k,l in np.ndindex(4,4,4,4))
        np.testing.assert_allclose(double,r.largest_margin_change)
