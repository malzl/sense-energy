"""Short turns on a shared card. With SLICE=12 a job stops after the saved result that ends closest to 12 minutes.

Every script here skips finished results, so the next start continues. Without SLICE nothing changes.
"""

import os
import sys
import time

START = LAST = time.monotonic()


def pause():
    """Called after every saved result. The next one is expected to take as long as the last."""
    global LAST
    now = time.monotonic()
    step, LAST = now - LAST, now
    if now - START + step / 2 > 60 * float(os.getenv("SLICE", "inf")):
        print("YIELD", flush=True)
        sys.exit(0)
