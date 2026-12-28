"""Release the two IFS4 lanes on contention. A watcher can signal only its own child."""

import argparse
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import pynvml as nv

from ensemble_source import WX

POLL = 0.1
QUIET = 20 * 60
HOLD = WX / "ifs4" / "last_yield"
ME = os.getuid()
# Early warning only. A compute context from any other UID is sufficient by itself.
LAUNCHER = re.compile(
    rb"^(?:torchrun|deepspeed|vllm|accelerate|tensorflow|jax|cuda|nvidia-cuda-mps)"
)
GPU_ARG = re.compile(
    rb"(?:^|[\x00 =/])(?:cuda(?:\d+|:\d+)?|torchrun|torch\.distributed\.run|deepspeed|--gpu(?:s|-id|-ids)?|--cuda|--accelerator[\x00 =]+gpu)(?:[\x00 =]|$)"
)


def log(*msg):
    print(time.strftime("%FT%TZ", time.gmtime()), *msg, flush=True)


def other_user(pid):
    try:
        return os.stat(f"/proc/{pid}").st_uid != ME
    except FileNotFoundError:
        # A short-lived GPU context could have just ended. Yield conservatively.
        return True


def launch_request(pid):
    """Recognise common GPU launchers without retaining command lines or user IDs."""
    proc = Path("/proc") / str(pid)
    try:
        if proc.stat().st_uid in (0, ME):
            return False
        name = (proc / "comm").read_bytes().strip().lower()
        if LAUNCHER.match(name):
            return True
        if name.startswith((b"python", b"uv", b"julia", b"train", b"run")):
            with (proc / "cmdline").open("rb") as f:
                return bool(GPU_ARG.search(f.read(2048).lower()))
    except (OSError, ValueError):
        pass
    return False


class Demand:
    def __init__(self):
        nv.nvmlInit()
        self.cards = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]
        if len(self.cards) < 2:
            raise RuntimeError("Cannot monitor both hospital cards")
        self.known = {int(p) for p in os.listdir("/proc") if p.isdigit()}
        self.pending = set()
        self.next_scan = 0
        self.locks = set()
        for i in (0, 1):
            s = Path(f"/tmp/card{i}.lane").stat()
            self.locks.add(f"{os.major(s.st_dev):02x}:{os.minor(s.st_dev):02x}:{s.st_ino}")

    def __call__(self):
        for card in self.cards:
            for proc in nv.nvmlDeviceGetComputeRunningProcesses(card):
                if other_user(proc.pid):
                    return "external GPU context"
        now = time.monotonic()
        if now >= self.next_scan:
            self.next_scan = now + 0.4
            # A user may be blocked on a lane before CUDA can register them.
            with open("/proc/locks") as locks:
                for line in locks:
                    if "->" not in line:
                        continue
                    fields = line.split()
                    if len(fields) > 6 and fields[6] in self.locks and other_user(int(fields[5])):
                        return "external card lock request"
            live = {int(p) for p in os.listdir("/proc") if p.isdigit()}
            # Recheck once in case the first sighting preceded exec().
            fresh = live - self.known
            candidates = fresh | (self.pending & live)
            self.known = live
            self.pending = fresh
            if any(launch_request(p) for p in candidates):
                return "GPU launcher detected"
        return None


def terminate(child):
    if child is None or child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=0.25)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def supervise(command, probe, hold, until, quiet=QUIET, poll=POLL):
    child = None
    waiting = False
    last_mark = 0
    try:
        while time.time() < until:
            if child is not None and child.poll() is not None:
                if child.returncode != 73:
                    return child.returncode
                child = None
                time.sleep(1)
                continue
            try:
                reason = probe()
            except (nv.NVMLError, OSError):
                reason = "GPU monitoring unavailable"
            now = time.time()
            if reason:
                if not waiting or now - last_mark >= 0.5:
                    hold.touch()
                    last_mark = now
            try:
                last_yield = hold.stat().st_mtime
            except FileNotFoundError:
                last_yield = 0
            if reason or now - last_yield < quiet:
                if not waiting:
                    log("Yielding both hospital GPUs.", reason or "Peer requested release.")
                terminate(child)
                child = None
                waiting = True
            elif child is None:
                log("Starting checkpointed worker. Monitoring both cards every", poll, "seconds.")
                child = subprocess.Popen(command)
                waiting = False
            time.sleep(poll)
        return 0
    finally:
        terminate(child)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("card", type=int, choices=(0, 1))
    parser.add_argument("--check", action="store_true")
    ns, rest = parser.parse_known_args()
    probe = Demand()
    try:
        if ns.check:
            log("Monitored cards", len(probe.cards), "status", probe() or "clear")
            return 0
        if os.environ.get("SENSE_IFS4") != "1":
            raise RuntimeError("Use ifs4.sh")
        deadline = int(rest[rest.index("--until") + 1])
        entry = Path(__file__).with_name("ifs4.sh").resolve()
        # --no-fork keeps the lock and Python worker in one process. This
        # monitor owns that PID and never signals a process found by NVML.
        command = [
            "flock",
            "-n",
            "-E",
            "73",
            "-F",
            f"/tmp/card{ns.card}.lane",
            "bash",
            str(entry),
            str(ns.card),
            "lane",
            *rest,
        ]
        HOLD.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
        return supervise(command, probe, HOLD, deadline)
    finally:
        nv.nvmlShutdown()


if __name__ == "__main__":
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    sys.exit(main())
