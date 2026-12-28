"""Cloud benchmark. Hold temporary copies of the weights on device to avoid transfers."""

import sys
import os
import torch
from panels import OUT, fit, tr, on_gpu
from backends import prepare


class Engine(fit.Engine):
    def snapshot(self):
        return {k: v.detach().clone() for k, v in self.m.net.state_dict().items()}


def init(name):
    prepare(name)
    torch.cuda.set_per_process_memory_fraction(0.52 if name == "t3" else 0.32)


if __name__ == "__main__":
    fit.OUT = OUT
    fit.prepare = init
    fit.Engine = Engine
    tr.data = on_gpu
    fit.run(
        sys.argv[1],
        ["redset"],
        [int(r) for r in sys.argv[2:]] or range(4),
        [int(k) for k in os.environ.get("CLOUD_FOLDS", "0,1,2,3,4").split(",")],
    )
