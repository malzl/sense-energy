"""Lossless NPZ compression for new quantile caches. Run after the forecasts finish."""

import os
import shutil
import zipfile
from tempfile import NamedTemporaryFile

from panel import RESULT


def pack(file):
    stat = file.stat()
    if stat.st_size < 5_000_000 or shutil.disk_usage(file.parent).free < stat.st_size * 2:
        return 0
    with zipfile.ZipFile(file) as src:
        if any(m.compress_type != zipfile.ZIP_STORED for m in src.infolist()):
            return 0
        with (
            NamedTemporaryFile(dir=file.parent, delete=False, suffix=".pack") as tmp,
            zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as dest,
        ):
            for key in src.namelist():
                with src.open(key) as a, dest.open(key, "w", force_zip64=True) as b:
                    shutil.copyfileobj(a, b, length=2**20)
        with zipfile.ZipFile(tmp.name) as z:
            assert src.namelist() == z.namelist()
            assert z.testzip() is None
            for k in z.namelist():
                assert (src.getinfo(k).CRC, src.getinfo(k).file_size) == (
                    z.getinfo(k).CRC,
                    z.getinfo(k).file_size,
                )
        assert file.stat().st_mtime_ns == stat.st_mtime_ns
        os.utime(tmp.name, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        os.replace(tmp.name, file)
    return stat.st_size - file.stat().st_size


if __name__ == "__main__":
    os.umask(0o077)
    for model in ["base", "chronos2", "timestral", "train"]:
        saved = sum(pack(f) for f in (RESULT / model).glob("*.npz"))
        print(model, "bytes saved", saved, flush=True)
