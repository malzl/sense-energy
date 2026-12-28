import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
R = '/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/'
t = Doc(R + 'tables.py')
t.sub('''TABLES = {f.__name__: f for f in (terms, positions, kinks, passes, default, sizes, rates, trees, context, confirm, crossed, audit)}''',
'''def library():
    """Example in an unmodified library: errors of the forecast at midnight and of its noon update by training windows."""
    d = pd.read_csv(DATA / "library.csv").set_index(["spacing", "metric"], verify_integrity=True)
    rows = []
    for spacing, name in (("daily", "A day apart"), ("hourly", "An hour apart")):
        q = d.loc[spacing]
        rows += [None] if rows else []
        rows += [[name if part == "in" else "", days, num(q.value[f"early_{part}"]), num(q.value[f"late_{part}"]), cell(q.loc[benefit])]
                 for part, days, benefit in (("in", "Training days", "train"), ("out", "The same days held out", "held"),
                                             ("later", "Later days", "later"))]
        rows.append(["", "In-sample gap (points)", "", "", cell(q.loc["gap"])])
    return lines(rows)


TABLES = {f.__name__: f for f in (terms, positions, kinks, passes, default, sizes, rates, trees, context, confirm, crossed, audit, library)}''')
t.save()
