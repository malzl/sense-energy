"""Exercise release and resumption with disposable CPU processes only."""

from types import SimpleNamespace
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import ifs4_watch as watch


class WatchTests(unittest.TestCase):
    def test_external_context_on_either_card_even_with_zero_memory(self):
        demand = watch.Demand.__new__(watch.Demand)
        demand.cards = [0, 1]
        demand.next_scan = float("inf")
        for where in (0, 1):

            def processes(card):
                result = [SimpleNamespace(pid=os.getpid(), usedGpuMemory=2048)]
                if card == where:
                    result.append(SimpleNamespace(pid=12345678, usedGpuMemory=0))
                return result

            with patch.object(
                watch.nv, "nvmlDeviceGetComputeRunningProcesses", side_effect=processes
            ):
                self.assertEqual(demand(), "external GPU context")
        with patch.object(
            watch.nv,
            "nvmlDeviceGetComputeRunningProcesses",
            return_value=[SimpleNamespace(pid=os.getpid())],
        ):
            self.assertIsNone(demand())

    def test_yield_releases_both_locks_and_resumes(self):
        from concurrent.futures import ThreadPoolExecutor

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            hold = root / "yield"
            marker = [root / f"run{i}" for i in (0, 1)]
            locks = [root / f"card{i}" for i in (0, 1)]

            def worker(i):
                code = (
                    "from pathlib import Path; import os, sys, time; "
                    "p=Path(sys.argv[1]); old=p.exists(); "
                    "p.open('a').write(str(os.getpid())+'\\n'); "
                    "time.sleep(0 if old else 10)"
                )
                command = [
                    "flock",
                    "-n",
                    "-E",
                    "73",
                    "-F",
                    str(locks[i]),
                    sys.executable,
                    "-c",
                    code,
                    str(marker[i]),
                ]

                def probe():
                    if (
                        i == 1
                        and all(p.exists() and p.stat().st_size > 0 for p in marker)
                        and not hold.exists()
                    ):
                        return "simulated request"

                return watch.supervise(command, probe, hold, time.time() + 5, quiet=1.0, poll=0.02)

            with ThreadPoolExecutor(2) as pool:
                tasks = [pool.submit(worker, i) for i in (0, 1)]
                timeout = time.monotonic() + 3
                while not hold.exists() and time.monotonic() < timeout:
                    time.sleep(0.01)
                self.assertTrue(hold.exists())
                time.sleep(0.25)
                for lock, m in zip(locks, marker):
                    with lock.open("a") as f:
                        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.assertEqual(len(m.read_text().splitlines()), 1)
                self.assertEqual([task.result() for task in tasks], [0, 0])
                for m in marker:
                    self.assertEqual(len(set(m.read_text().splitlines())), 2)

    def test_no_start_when_busy(self):
        with tempfile.TemporaryDirectory() as d, patch.object(subprocess, "Popen") as start:
            watch.supervise(
                ["never"], lambda: "busy", Path(d) / "yield", time.time() + 0.05, poll=0.01
            )
            start.assert_not_called()


if __name__ == "__main__":
    unittest.main()
