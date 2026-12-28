"""Verify the public inputs offline. Only --download makes network requests."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

BOLT = "b2a474ce261ca45f27a2113e01fc731cf34f9095"
TTM = "d6a79570cac0f33d526601cd3a0fc7c80a8f9a2f"
ROOT = Path(__file__).resolve().parent
BASE = Path(os.getenv("AUDIT_INPUTS", ROOT / "inputs")).expanduser()
REGISTERS = Path(os.getenv("AUDIT_REGISTERS", ROOT / "registers")).expanduser()
DEST = Path(os.getenv("AUDIT_OUTPUTS", ROOT / "outputs")).expanduser()
DEFAULTS = {
    "CHRONOS2_ROOT": BASE / "chronos2",
    "BOLT_TINY": BASE / "bolt-tiny",
    "BOLT_MINI": BASE / "bolt-mini",
    "TTM_ROOT": BASE / "ttm",
    "UCI_ZIP": BASE / "uci.zip",
    "NOAA_CACHE": BASE / "noaa",
}
HF = "https://huggingface.co/"
# Directory variable, URL prefix, and SHA-256 by relative file name.
PUBLIC = {
    "modern": (
        "CHRONOS2_ROOT",
        f"{HF}amazon/chronos-2/resolve/29ec3766d36d6f73f0696f85560a422f50e8498c/",
        {
            "config.json": "ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031",
            "model.safetensors": "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42",
        },
    ),
    "bolt": (
        "BOLT_TINY",
        f"{HF}amazon/chronos-bolt-tiny/resolve/{BOLT}/",
        {
            "config.json": "278f0086733031635fb1c861cb01c1bad6477420c7fcb19381a2993e335785e0",
            "model.safetensors": "75068728d376d2bec670379eeef4bfb4d24c0cfe24d957451f8d19b447030a32",
        },
    ),
    "ttm": (
        "TTM_ROOT",
        f"{HF}ibm-granite/granite-timeseries-ttm-r2/resolve/{TTM}/",
        {
            "config.json": "5e2367547c103e92cb8ebc63cbd5ad4d7bf83facad5a2a2ec261fa770ed659d5",
            "model.safetensors": "a706726a7eb01bbcb42994b7dcb3c06ea9557898dbae8d480eb04fe8ccb89710",
        },
    ),
    "uci": (
        "UCI_ZIP",
        "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip",
        {"": "f6c4d0e0df12ecdb9ea008dd6eef3518adb52c559d04a9bac2e1b81dcfc8d4e1"},
    ),
    "mini": (
        "BOLT_MINI",
        f"{HF}amazon/chronos-bolt-mini/resolve/main/",
        {
            "config.json": "4299e93f30bb8d99d8f7dbaa39a1dfc6bf827ae67d4ef4c0b6ba4ca3df514980",
            "model.safetensors": "1a1a4297f132b808c5c7da24e3cce549d519c01ff5c2661fcad404baba018f24",
        },
    ),
}


def paths():
    return {
        name: Path(os.getenv(name, path)).expanduser().absolute() for name, path in DEFAULTS.items()
    }


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name}. Check the pinned version.")


def fetch(url, path, digest):
    """Stage atomically without replacing a pre-existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        with urlopen(url, timeout=180) as response, staged.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        verify(staged, digest)
        os.link(staged, path)


def check(groups, download=False):
    resolved = paths()
    for group in groups:
        variable, prefix, files = PUBLIC[group]
        for name, digest in files.items():
            path = resolved[variable] / name
            if path.exists():
                verify(path, digest)
            elif download:
                fetch(prefix + name, path, digest)
            else:
                raise FileNotFoundError(f"Missing {path}. Run inputs.py --download --only {group}")
            print(f"Verified {group} {path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing public files")
    parser.add_argument("--only", nargs="+", choices=list(PUBLIC), default=list(PUBLIC))
    args = parser.parse_args()
    check(args.only, args.download)
