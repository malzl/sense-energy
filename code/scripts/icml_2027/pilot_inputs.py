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
FEV = "d3e7e720f4158eab03ebcb021f1cce779cd92acc"
BASE = Path(os.getenv("PILOT_INPUTS", "~/.cache/sense-icml27")).expanduser()
DEFAULTS = {
    "BOLT_TINY": BASE / "bolt",
    "TTM_ROOT": BASE / "ttm",
    "UCI_ZIP": BASE / "uci.zip",
    "FEV_DATA": BASE / "fev" / FEV,
}
HF = "https://huggingface.co/"
# Directory variable, URL prefix, and SHA-256 by relative file name.
PUBLIC = {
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
    "regional": (
        "FEV_DATA",
        f"{HF}datasets/autogluon/fev_datasets/resolve/{FEV}/",
        {
            "entsoe/30T/train-00000-of-00001.parquet": "3841d2213f84478615832c2c8ebce0e095224eda104d10937915daa5396ba977",
            "ercot/1H/train-00000-of-00001.parquet": "40d2f8dd8742ea9e8afeda65eb542bdc2109d5f2b29d8ce8777635a0f4baa0fc",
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
                raise FileNotFoundError(
                    f"Missing {path}. Run pilot_inputs.py --download --only {group}"
                )
            print(f"Verified {group} {path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing public files")
    parser.add_argument("--only", nargs="+", choices=list(PUBLIC), default=list(PUBLIC))
    args = parser.parse_args()
    check(args.only, args.download)
