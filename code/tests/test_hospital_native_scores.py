"""Verify the native-grid scores and whole-day ensemble score against elementary cases."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/hospital_forecast"))
from epicl_matched_donors import path_energy
from proper_scorecard import metrics
from spatial import LEVELS


class SingleSite:
    y = np.array([4.0, 8.0])
    ns = 1
    dates = 1

    @staticmethod
    def collect(v):
        return np.sum(v)

    @staticmethod
    def estimate(_, total):
        return 100 * total / 12


def test_point_mass_special_cases():
    grid = np.full((2, len(LEVELS)), 5.0)
    stats, losses, _ = metrics(SingleSite(), grid, LEVELS, np.array([5, 5]))
    assert np.isclose(stats["crps_kwh"], 2)
    assert stats["mae_kwh"] == 2
    assert np.isclose(stats["wis_kwh"], 2)
    assert np.isclose(stats["interval_score80_kwh"], 20)
    assert stats["brier"] == 0.5
    assert len(losses) == len(LEVELS)


def test_temporal_energy_uses_all_pairs_and_fixed_scale():
    draws = np.array([[0, 1], [1, 1], [3, 4]], dtype=float)
    obs = np.array([1, 2], dtype=float)
    expected = (
        (
            np.linalg.norm(draws - obs, axis=1).mean()
            - 0.5 * np.linalg.norm(draws[:, None] - draws[None, :], axis=2).mean()
        )
        / np.sqrt(2)
        / 4
    )
    assert np.isclose(path_energy(draws, obs, 4), expected)
    assert path_energy(np.tile(obs, (3, 1)), obs, 4) == 0
