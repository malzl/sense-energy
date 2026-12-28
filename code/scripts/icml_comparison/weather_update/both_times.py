"""Same two times and score as the electricity experiment, now at hourly intervals."""

import sys

from cases import BASE, OUT, ROOT

sys.path.insert(0, str(ROOT / "code/scripts/icml_comparison/transfer_views"))
sys.path.insert(0, str(BASE / "issue_extension"))
import dual
import issue_weather
from dual import torch

if __name__ == "__main__":
    old, new = issue_weather.episodes()
    assert old[4].max() * 24 + 47 < new[4].min() * 24 - 351
    assert len(old[0]) == 204 and len(new[1]) == 969
    dual.D = OUT
    dual.ARMS = ["observed"]
    dual.ft.ordered = lambda _: old
    dual.ft.later = lambda _: new
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dual.run("noaa")
    torch.cuda.synchronize()
