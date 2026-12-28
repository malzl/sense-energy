"""A job stops only after a saved result, and only at the one that ends closest to its limit."""

import pytest
import turns


@pytest.mark.parametrize(
    ("start", "last", "stops"),
    [
        (5.6, 5.6, False),
        (11.4, 5.7, True),
        (7.5, 7.5, False),
        (15, 7.5, True),
        (11.7, 0.4, False),
        (12.1, 0.4, True),
    ],
)
def test_turn_ends_near_its_limit(monkeypatch, capsys, start, last, stops):
    """Minutes since the start and since the last result, with a limit of 12."""
    monkeypatch.delenv("SLICE", raising=False)
    turns.pause()  # no limit
    now = turns.time.monotonic()
    monkeypatch.setenv("SLICE", "12")
    monkeypatch.setattr(turns, "START", now - 60 * start)
    monkeypatch.setattr(turns, "LAST", now - 60 * last)
    if stops:
        with pytest.raises(SystemExit) as stop:
            turns.pause()
        assert stop.value.code == 0 and "YIELD" in capsys.readouterr().out
    else:
        turns.pause()
        assert now - 1 < turns.LAST
