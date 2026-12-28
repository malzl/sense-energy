from refit_study import *
from bridge import matrix, predict
import datetime, json, sys


def calc(d, epoch):
    v = matrix(d[f"cr_{epoch}"], d["bit"]).astype(float).mean(0)
    p = predict(v, 70)
    return dict(cells=v.tolist(), g=p["g"], V50=p["balanced"], V70=p["predicted"], P70=p["shift"])


def record(root):
    assert set(PANELS) == {"uci", "sense"}
    assignments = {}
    forecasts = {}
    for src in PANELS:
        for stage in ("base", "history", "seeds", "repeat"):
            for args in plan(stage):
                x = spec(src, *args)
                assignments[x.register.name] = hashlib.sha256(x.register.read_bytes()).hexdigest()
                if stage != "base":
                    assert not (DEST / x.filename).exists()
        x = spec(src, *next(plan("base")))
        with np.load(DEST / x.filename) as d:
            assert d["train"].all() and d["tagged"].all()
            np.testing.assert_array_equal(np.load(x.register), d["bit"])
            forecasts[src] = {str(e): calc(d, e) for e in PASSES}
    y = dict(
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        purpose="Prediction from precisely one balanced fit per panel, before any history-length refits for this check. Earlier analyses used these data and informed this design.",
        primary="Portugal (uci), 16 passes, target B(0.7), predicted by P70. Report signed error B(0.7) minus P70 in percentage points, absolute error against predicting zero and directions.",
        secondary="SENSE at 16 passes and both panels after 1, 2, 4 and 8 passes. Compare V70 to the actual reused gain and P70 to B(0.7)-B(0.5). Estimate conditional intervals with 14 and 28 day blocks as for issue time.",
        target="A is the last 96 half hours, B is the last 336, ending at 16:30 before the same 48 target half hours. Training loss uses a common divisor from the last 96 readings for each date. Nine-quantile CRPS, same panel-specific scaling and date sets as for issue time.",
        signs="V=100(1-L_B/L_A) so positive V favours seven days. B(s)=V_withheld(s)-V_reused(s), P70=V50-V70. Positive P predicts that reuse understates the benefit of longer history. V50 and V70 are predictions on reused dates. Cell order AA,AB,BA,BB, assignment first.",
        experiment="Chronos-Bolt Tiny at 1e-4, balanced full fit seed 6100. Five matched folds at 50% and 70% two-day histories. Split seed 411089, optimisation seeds 6101 through 6105. Give both dates A on a random 40% of retained pairs at 70%, to nearest pair. Same signs, folds and seeds across shares. Each date is evaluated under both tasks by the four models that used it and by the one that did not.",
        predictions=forecasts,
        assignments=assignments,
    )
    f = root / "history_prediction.json"
    with f.open("x") as out:
        out.write(json.dumps(y, sort_keys=True, indent=2, allow_nan=False) + "\n")
    h = hashlib.sha256(f.read_bytes()).hexdigest()
    with (root / "history_prediction_sha256.txt").open("x") as out:
        out.write(h + "  history_prediction.json\n")
    print(y["utc"], h, flush=True)
    for s in PANELS:
        print(s, y["predictions"][s]["16"])


if __name__ == "__main__":
    record(Path(sys.argv[1]))
