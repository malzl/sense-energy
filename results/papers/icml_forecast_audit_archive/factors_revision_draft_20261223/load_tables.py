"""Rows of every table that shows the bias, by LaTeX label."""
import importlib.util, sys
R = "/tmp/claude-1018/s/533246995823/scratchpad/stage/replication"
sys.path[:0] = [R, R + "/domains"]
def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
P = load("practice_tables", R + "/practice/tables.py")
D = load("domain_tables", R + "/domains/paper_tables.py")
import transfer_tables as tt, issue_tables as it, interval_table as iv, grid_table as gt, update as u, origin_split as o
ROWS = {f"tab:{k}": P.TABLES[v]() for k, v in dict(passes="passes", default="default", size="sizes", rates="rates", trees="trees", context="context", confirm="confirm",
        crossed="crossed", shares="share_line", reversals="reversals", sizeterm="size_terms", example="library", layout="positions").items()}
ROWS |= {"tab:full": tt.make()["values"], "tab:c2gaps": it.make()["gaps"], "tab:resample": iv.intervals(), "tab:crossmodels": gt.make(),
         "tab:domainbenefits": D.make()[1], "tab:epochs": o.epoch_table(), "tab:intermediate": u.intermediate()}
