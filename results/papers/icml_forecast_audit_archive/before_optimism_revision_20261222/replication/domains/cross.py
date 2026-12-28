"""Use the unmodified model-family protocol for two public tasks."""

from panels import OUT, fit, tr, on_gpu
import sys

if __name__ == "__main__":
    fit.OUT = OUT
    tr.data = on_gpu
    fit.run(sys.argv[1], sys.argv[2:] or ["noaa", "seattle"], range(4), range(5))
