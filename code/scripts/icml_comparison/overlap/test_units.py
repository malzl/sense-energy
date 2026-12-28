"""Independent unit check of gaps, outcomes, probability mass and readout."""

import numpy as np
from controlled_frequency import measure, torch


def test_forecast_window():
    class Known:
        def eval(self):
            return self

        def __call__(self, context):
            factor = context.shape[1] // 112
            t = torch.arange(64, dtype=torch.float32)
            offsets = torch.arange(-4, 5, dtype=torch.float32)
            # Output a known time trend in common 90 minute units.
            self.quantile_preds = ((t - (factor - 1) / 2) / factor)[None, None] + offsets[
                None, :, None
            ]
            return self

    x = torch.zeros(1, 336)
    y = torch.arange(16, dtype=torch.float32).repeat_interleave(3)[None] + 6.0
    score = measure(Known(), x, y, torch.tensor([100.0]))
    u = np.repeat(np.arange(-4, 5, dtype=float), [3, 2, 2, 2, 2, 2, 2, 2, 3])
    expected = np.abs(u - 1).mean() - 0.5 * np.abs(u[:, None] - u[None, :]).mean()
    np.testing.assert_allclose(score[:, :, 0], np.tile([expected, 1.0], (3, 1)), atol=2.0e-6)
