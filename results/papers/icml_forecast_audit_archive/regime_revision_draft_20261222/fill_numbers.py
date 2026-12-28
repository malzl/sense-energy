"""Fill {fig:x}, {tab:x}, {app:x} and {sec:x} in the guides with the numbers of the final build."""
import re, sys
from pathlib import Path
aux, dest = Path(sys.argv[1]).read_text(), Path(sys.argv[2])
num = dict(re.findall(r"\\newlabel\{((?:fig|tab|app|sec|eq):[^}]*)\}\{\{([^}]*)\}", aux))
docs = Path(__file__).parent / "docs"
for name, target in (("README.md.in", "replication/README.md"), ("domains_README.md.in", "replication/domains/README.md"),
                     ("issue_times_README.md.in", "replication/issue_times/README.md"), ("practice_README.md.in", "replication/practice/README.md"), ("STATUS.md.in", "STATUS.md"), ("CLAIMS.md.in", "CLAIMS.md")):
    if not (docs / name).exists():
        print("missing", name); continue
    s = re.sub(r"\{((?:fig|tab|app|sec|eq):[^}]*)\}", lambda m: num[m[1]], (docs / name).read_text())
    (dest / target).write_text(s); print("filled", target)
