"""Re-run unchanged four-destination origin checks in a separate output directory."""

import sys

sys.path.append(sys.argv[2])
from updated_mobility import OUT, PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "code/scripts/external"))
import foundation_footfall as ff
import foundation_origins as fo

for module, label in [(fo, "visitor_origins"), (ff, "overlap_footfall")]:
    folder = OUT / "legacy_fm"
    (folder / "foundation_comparison").mkdir(parents=True, exist_ok=True)
    sub = folder / "mobility2"
    sub.mkdir(exist_ok=True)
    (sub / "origin_profiles.json").write_bytes((OUT / "legacy_origin_profiles.json").read_bytes())
    module.REPORTS_DIR = folder
    dest = folder / "foundation_comparison" / f"{sys.argv[1]}_{label}.json"
    if not dest.exists():
        module.run(sys.argv[1])
