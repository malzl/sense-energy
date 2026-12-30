"""Copy the study scripts to replication/practice, with public inputs and package paths.

Every change is an exact replacement that has to match, so the copies cannot drift from the originals.
Run again after any edit of code/scripts/icml_comparison/practice.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "code/scripts/icml_comparison/practice"
DST = Path(os.getenv("PACKAGE_DIR", ROOT / "results/papers/icml_forecast_audit/replication/practice"))  # a staging copy, if set
HEAD = '''HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "domains")]
'''
HUB = 'Path(os.getenv("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))'
EDITS = {
    "design.py": [
        ('''import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results/experiments/icml_comparison/practice"
ELECTRICITY = ROOT / "results/experiments/icml_comparison/overlap"
SOURCES = ("sense", "uci")
''', '''import os
import sys
from pathlib import Path

import numpy as np

''' + HEAD + '''from inputs import DEST  # noqa: E402
from sampling import read  # noqa: E402

ROOT = HERE.parent
OUT = DEST / "practice"
SOURCES = ("uci",)  # the SENSE series cannot be shared
'''),
        ('''def electricity(src):
''', '''def panel(src):
    """The public series. The archive takes a minute to parse, so the result is kept beside the outputs."""
    path = OUT / f"{src}_series.npz"
    if not path.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        part = OUT / f"{src}_{os.getpid()}.part"
        with part.open("wb") as f:
            np.savez(f, **read(src))
        part.replace(path)
    with np.load(path) as f:
        return dict(f)


def electricity(src):
'''),
        ('''    with np.load(ELECTRICITY / f"{src}.npz") as f:
        d = {k: f[k] for k in ("x", "scale", "g", "ends")}
''', '''    d = panel(src)
'''),
        ('''

if str(ROOT / "code/scripts/icml_comparison/recall") not in sys.path:
    sys.path[:0] = [str(ROOT / "code/scripts/icml_comparison" / d) for d in ("transfer_views", "recall", "overlap")]
''', "\n"),
    ],
    "fits.py": [],
    "report.py": [],
    "trees.py": [
        ('''import numpy as np

OUT = D.OUT / "trees"''', '''import numpy as np
import pandas as pd

OUT = D.OUT / "trees"'''),
        ('''    with np.load(D.ELECTRICITY / f"{src}.npz") as f:
        raw, ends, dow, doy = f["x"], f["ends"], f["dow"], f["doy"]
''', '''    d = D.panel(src)
    raw, ends = d["x"], d["ends"]
    dates = pd.date_range("2012-01-01", periods=raw.shape[1] // D.H)
    dow, doy = dates.dayofweek.to_numpy(), dates.dayofyear.to_numpy()
'''),
        ("    python trees.py sense 0 ", "    python trees.py uci 0 "),
        ("FOLDS=0,1 python trees.py sense 0 ", "FOLDS=0,1 python trees.py uci 0 "),
    ],
    "ridge.py": [
        ('''ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "code/scripts/icml_comparison" / d) for d in ("recall", "overlap")]
OUT = ROOT / "results/experiments/icml_comparison/practice/tables"
''', '''sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inputs import DEST  # noqa: E402

OUT = DEST / "practice/tables"
'''),
        ("    python ridge.py sense\n", "    python ridge.py uci\n"),
    ],
    "ridge_terms.py": [("    python ridge_terms.py sense\n", "    python ridge_terms.py uci\n")],
    "library_example.py": [
        ("import os\nimport time\n", "import os\nimport sys\nimport time\n"),
        ('''ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results/experiments/icml_comparison/practice/library"
''', '''sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inputs import DEST  # noqa: E402

OUT = DEST / "practice/library"
'''),
        ('''Path.home() / ".cache/huggingface/hub/datasets--autogluon''', HUB + ' / "datasets--autogluon'),
    ],
    "library_queue.py": [],
    "library_report.py": [],
    "library_matched.py": [],
    "library_matched_report.py": [],
    "saved_curves.py": [
        ('''ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "code/scripts/icml_comparison" / d) for d in ("recall", "overlap")]
import issue_summary as s  # noqa: E402

OUT = ROOT / "results/experiments/icml_comparison/practice/tables"
''', '''sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import issue_summary as s  # noqa: E402
from inputs import DEST  # noqa: E402

OUT = DEST / "practice/tables"
'''),
    ],
    "skill_curves.py": [
        ('''ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "code/scripts/icml_comparison" / d) for d in ("recall", "overlap")]
import issue_summary as s  # noqa: E402

OUT = ROOT / "results/experiments/icml_comparison/practice/tables"
''', '''sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import issue_summary as s  # noqa: E402
from inputs import DEST  # noqa: E402

OUT = DEST / "practice/tables"
'''),
    ],
    "site_rules.py": [
        ('''ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "code/scripts/icml_comparison" / d) for d in ("recall", "overlap")]
import forecast_transfer as ft  # noqa: E402
from application import weights  # noqa: E402
''', '''sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import forecast_transfer as ft  # noqa: E402
from application import weights  # noqa: E402
from inputs import DEST  # noqa: E402
'''),
        ('''ROOT / f"results/experiments/icml_comparison/practice/tables/site_rules_{src}.csv"''',
         '''DEST / f"practice/tables/site_rules_{src}.csv"'''),
    ],
    "gradients.py": [
        ('''ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "code/scripts/icml_comparison" / d) for d in ("domains", "families", "transfer_views")]
import panels as P  # noqa: E402
''', '''ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "domains"), str(ROOT)]
import panels as P  # noqa: E402
from inputs import DEST  # noqa: E402
'''),
        ('''OUT = ROOT / "results/experiments/icml_comparison/practice/gradients"''', '''OUT = DEST / "practice/gradients"'''),
    ],
    "similarity.py": [],
    "clipping.py": [],
    "steps.py": [('sys.argv[1:] or ["sense", "uci"]', 'sys.argv[1:] or ["uci"]')],
    "timesfm25.py": [
        ('''from pathlib import Path

import torch
''', '''import os
from pathlib import Path

import torch
'''),
        ('''Path.home() / ".cache/huggingface/hub/models--google''', HUB + ' / "models--google'),
    ],
    "confirm.py": [
        ('''Path.home() / ".cache/huggingface/hub/datasets--autogluon''', HUB + ' / "datasets--autogluon'),
    ],
    "confirm_report.py": [],
    "crossed.py": [],
    "turns.py": [],
    "gradient_report.py": [
        ('''PAPER = D.ROOT / "results/papers/icml_forecast_audit/replication/domains/tables/estimates.csv"
''', '''PAPER = D.ROOT / "domains/tables/estimates.csv"
'''),
    ],
    "similarity_report.py": [],
    "factors.py": [
        ('''ROOT = Path(__file__).resolve().parents[4]
CODE = ROOT / "code/scripts/icml_comparison"
EXP = ROOT / "results/experiments/icml_comparison"
paths = [str(CODE / d) for d in ("recall", "overlap", "transfer_views", "families", "domains")]
paths += [str(ROOT / "code/scripts/icml_2027"), str(EXP / "recall/issue_extension")]
if "domains" in sys.argv[1:]:  # both this folder and `families` have a module called report
    sys.path[:0] = paths
else:
    sys.path += paths
OUT = EXP / "practice/tables"
''', '''HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
if "domains" in sys.argv[1:]:  # both this folder and `domains` have a module called report
    sys.path.insert(0, str(HERE.parent / "domains"))
from inputs import DEST  # noqa: E402

OUT = DEST / "practice/tables"
'''),
        ('''(("bolt", ("sense", "uci", "noaa")), ("c2", ("sense", "uci")))''', '''(("bolt", ("uci", "noaa")), ("c2", ("uci",)))'''),
        ("    from arms import saved\n", ""),
        ("    from dual_stats import boot\n    from panels import SOURCES, fit, tr\n",
         "    from dual_stats import boot\n    from halves import path as saved\n    from panels import SOURCES, fit, tr\n"),
        ('''for rank in (2, 32):  #''', '''for rank in (2, 32) if (DEST / "rank").exists() else ():  #'''),
        ('''EXP / f"recall/transfer_views/rank/{src}''', '''DEST / f"rank/{src}'''),
    ],
    "shares.py": [
        ('''ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "code/scripts/icml_comparison/recall")]
import grid_summary as gs  # noqa: E402
import transfer_estimates as est  # noqa: E402
''', '''sys.path.append(str(Path(__file__).resolve().parents[1]))
import grid_summary as gs  # noqa: E402
import transfer_estimates as est  # noqa: E402
from inputs import DEST  # noqa: E402
'''),
        ('''OUT = ROOT / "results/experiments/icml_comparison/practice/tables"''', '''OUT = DEST / "practice/tables"'''),
        ("    python shares.py sense        # or uci\n", "    python shares.py uci\n"),
    ],
    "ridge_shares.py": [("    python ridge_shares.py sense\n", "    python ridge_shares.py uci\n")],
    "bias_parts.py": [
        ('''ROOT = Path(__file__).resolve().parents[4]
CODE = ROOT / "code/scripts/icml_comparison"
OUT = ROOT / "results/experiments/icml_comparison/practice/tables"
PAPER = ROOT / "results/papers/icml_forecast_audit/replication"
''', '''PAPER = Path(__file__).resolve().parents[1]
sys.path.append(str(PAPER))
from inputs import DEST  # noqa: E402

OUT = DEST / "practice/tables"
'''),
        ('''    str(CODE / d)
    for d in dict(
        targets=("domains", "families", "transfer_views"),
        weighting=("domains", "families", "transfer_views"),
        level=("domains", "families", "transfer_views"),
        intermediate=("recall/intermediate", "recall"),
        contrasts=(),
    ).get(part, ("recall",))
''', '''    str(PAPER / d)
    for d in dict(targets=("domains",), weighting=("domains",), level=("domains",), intermediate=("issue_times",)).get(part, ())
'''),
        ('''    for src in ("sense", "uci"):
        meta, z, compare''', '''    for src in ("uci",):
        meta, z, compare'''),
        ("    from arms import saved\n    from dual_stats import band, boot\n    from panels import SOURCES, fit, tr\n",
         "    from dual_stats import band, boot\n    from halves import path as saved\n    from panels import SOURCES, fit, tr\n"),
        ("    from arms import saved\n    from panels import SOURCES, fit, tr\n    from scipy.stats import spearmanr\n",
         "    from halves import path as saved\n    from panels import SOURCES, fit, tr\n    from scipy.stats import spearmanr\n"),
    ],
    "size_term.py": [],
    "size_report.py": [],
    "test_factors.py": [], "test_size_term.py": [],
    "test_design.py": [], "test_report.py": [], "test_ridge.py": [], "test_trees.py": [],
    "test_confirm.py": [], "test_confirm_report.py": [], "test_crossed.py": [], "test_gradient_report.py": [],
    "test_turns.py": [], "test_ridge_terms.py": [], "test_library_example.py": [], "test_skill_curves.py": [],
    "ridge_root.py": [], "ridge_mix.py": [], "leaderboards.py": [],
    "PROTOCOL.md": [], "CONFIRM.md": [],
}


def main():
    for name, pairs in EDITS.items():
        s = (SRC / name).read_text()
        for old, new in pairs:
            assert s.count(old) == 1, (name, s.count(old), old[:80])
            s = s.replace(old, new)
        assert "/home/" not in s and "icml_comparison\"" not in s and "parents[4]" not in s, name
        (DST / name).write_text(s)
    audit = DST / "audit"
    audit.mkdir(exist_ok=True)
    for name in ("papers.csv", "tutorials.csv", "libraries.csv", "rule_v1.txt", "amendment_1.txt", "strings.json"):
        (audit / name).write_bytes((ROOT / "results/experiments/icml_comparison/practice/audit" / name).read_bytes())
    print(len(EDITS), "files copied")


if __name__ == "__main__":
    main()
