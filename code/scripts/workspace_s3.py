"""Encrypted copy of the whole workspace in the private London bucket, and its restoration on another machine.

    python3 workspace_s3.py save [GROUP ...]          new and changed files only, can be repeated at any time
    python3 workspace_s3.py verify [N]                every pack: size and SHA-256 in S3; N random packs: download, decrypt, compare each file
    python3 workspace_s3.py list [TEXT]               files in the copy (paths that contain TEXT)
    python3 workspace_s3.py restore [TEXT ...] [--ram DIR] [--notes DIR] [--force]
                                                      all files, or paths that contain one of the TEXTs; existing files stay unless --force

Needs Python 3.11, the AWS command line (`aws login --profile NAME`, NAME in SENSE_AWS_PROFILE), gpg and zstd. No Python packages.
Bucket: SENSE_BUCKET or the file rolling/private/forecast_bucket. Key: SENSE_KEY_FILE or ~/.config/sense-energy/workspace_key.
Without the key file, the owner of the SSH key of this machine can decrypt KEY.rsa in the bucket (see README.txt there).

Files are packed (tar, zstd) and encrypted (gpg, AES-256) on this machine. The packs hold readings by hospital: never publish them
or the key. Credentials (.env and similar) are never copied. Deleted files stay in the copy; the newest version of a path counts.
"""

import base64
import csv
import hashlib
import io
import json
import os
import random
import re
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAM = Path("/dev/shm")
NOTES = Path(os.environ.get("SENSE_NOTES", Path.home() / ".cache/sense-energy-notes"))
EXTRA = (
    Path.home() / ".config/sense-energy/extra_folders"
)  # one path below /tmp in each line, saved as notes/tmp/...
PROFILE = os.environ.get("SENSE_AWS_PROFILE", "eomer-nicolas")
KEY = Path(os.environ.get("SENSE_KEY_FILE", Path.home() / ".config/sense-energy/workspace_key"))
STATE = Path.home() / ".local/state/sense-energy/workspace_s3"
WORK = (
    Path(os.environ.get("SENSE_WORK", RAM if RAM.is_dir() else "/tmp"))
    / f"workspace-s3-{os.getuid()}"
)
PREFIX = "sense-energy/v1/"
SIZE = 1_000_000_000  # raw bytes in one pack; larger files get their own pack
SKIP = {
    ".venv",
    ".git",
    "__pycache__",
    ".ruff_cache",
    ".pytest_cache",
    ".mypy_cache",
    "node_modules",
}
SECRET = re.compile(
    r"(^|/)(\.env(\.(?!example)[^/]*)?|\.netrc|\.cdsapirc[^/]*|credentials(\.(json|txt|csv))?|auth\.json|id_(rsa|ed25519)|(?!cacert)[^/]*\.pem)$"
)
PACKERS = int(os.environ.get("SENSE_PACKERS", 6))
SEND = int(os.environ.get("SENSE_SENDERS", 12))
CPU = None  # in each worker: how many may pack at the same time


def bucket():
    f = ROOT / "results/experiments/clinical_review/profiles/rolling/private/forecast_bucket"
    return os.environ.get("SENSE_BUCKET") or f.read_text().strip()


def aws(*args, **kw):
    r = subprocess.run(
        ["aws", "--profile", PROFILE, "--region", "eu-west-2", "--output", "json", *args],
        capture_output=True,
        text=True,
        **kw,
    )
    if r.returncode:
        raise RuntimeError(r.stderr.strip()[-400:])
    return json.loads(r.stdout) if r.stdout.strip().startswith("{") else r.stdout


def private():
    c = aws("s3api", "get-public-access-block", "--bucket", bucket())[
        "PublicAccessBlockConfiguration"
    ]
    assert len(c) == 4 and all(c.values()), "the bucket is not private"


def gpg(*args):
    return [
        "gpg",
        "--batch",
        "--yes",
        "--quiet",
        "--no-symkey-cache",
        "--pinentry-mode",
        "loopback",
        "--passphrase-file",
        str(KEY),
        *args,
    ]


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").digest()


# ---------------------------------------------------------------- what belongs to the copy
def sources():
    """(group, name in the copy, path, size, mtime) of every file and link."""

    def walk(top, name, group, skip=SKIP):
        folders = [str(top)]
        while folders:
            folder = folders.pop()
            with os.scandir(folder) as entries:
                for e in sorted(entries, key=lambda e: e.name):
                    if e.is_dir(follow_symlinks=False):
                        if e.name not in skip:
                            folders.append(e.path)
                        continue
                    n = name + e.path[len(str(top)) :]
                    if SECRET.search(n) or not (e.is_symlink() or e.is_file()):
                        continue
                    try:
                        s = e.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    yield group(n), n, e.path, s.st_size, s.st_mtime_ns

    def repo(n):
        k = n.split("/")
        if n.startswith("repo/results/experiments/") and len(k) > 4:
            return "results-" + k[3]
        return "data" if n.startswith("repo/code/data/") else "repo"

    yield from walk(ROOT, "repo", repo)
    for top in sorted(RAM.glob("sense-*")) if RAM.is_dir() else []:
        yield from walk(top, f"ram/{top.name}", lambda n, g=f"ram-{top.name}": g)
    if NOTES.is_dir():
        yield from walk(NOTES, "notes", lambda n: "notes")
    for top in map(
        Path, sorted(set(EXTRA.read_text().split("\n")) - {""}) if EXTRA.exists() else []
    ):
        n = f"notes/tmp/{top.relative_to('/tmp')}"
        if top.is_dir():
            yield from walk(top, n, lambda n: "notes-tmp", SKIP | {"site-packages"})
        elif top.is_file():
            yield "notes-tmp", n, str(top), top.stat().st_size, top.stat().st_mtime_ns


def stamp(p):
    s = os.lstat(p)
    return s.st_size, s.st_mtime_ns


# ---------------------------------------------------------------- journal: one JSON file for each pack
def journal():
    STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    return [json.loads(f.read_text()) for f in sorted(STATE.glob("*.json"))]


def newest(packs):
    """path -> (size, mtime, sha256, link, pack), the newest pack last."""
    out = {}
    for p in sorted(packs, key=lambda p: p["time"]):
        for n, size, mtime, sha, link in p["files"]:
            out[n] = (size, mtime, sha, link, p["pack"])
    return out


class Counter:
    """The position in a pipe, which tarfile asks for."""

    def __init__(self, f):
        self.f, self.n = f, 0

    def write(self, b):
        self.f.write(b)
        self.n += len(b)
        return len(b)

    def tell(self):
        return self.n


class Reader:
    """File object that also calculates the SHA-256."""

    def __init__(self, f):
        self.f, self.h = f, hashlib.sha256()

    def read(self, n=-1):
        b = self.f.read(n)
        self.h.update(b)
        return b


def pack(items, out):
    """Write one encrypted pack and return its list of files."""
    done, gone = [], []
    with open(out, "wb") as f:
        z = subprocess.Popen(
            ["zstd", "-q", "-1", "-T1", "-c"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        g = subprocess.Popen(
            gpg("--symmetric", "--cipher-algo", "AES256", "--compress-algo", "none", "-o", "-"),
            stdin=z.stdout,
            stdout=f,
        )
        z.stdout.close()
        with tarfile.open(
            fileobj=Counter(z.stdin), mode="w", copybufsize=1 << 20, format=tarfile.PAX_FORMAT
        ) as t:
            for n, p in items:
                try:
                    size, mtime = stamp(p)
                    i = t.gettarinfo(p, n)
                    src = open(p, "rb") if i.isreg() or i.islnk() else None  # noqa: SIM115
                except FileNotFoundError:
                    gone.append(n)
                    continue
                i.uid = i.gid = 0
                i.uname = i.gname = ""
                if (
                    src is None
                ):  # links inside the repository become relative, so that they work elsewhere
                    if i.linkname.startswith(str(ROOT)):
                        i.linkname = os.path.relpath(i.linkname, os.path.dirname(p))
                    t.addfile(i)
                    done.append((n, size, mtime, "", i.linkname))
                    continue
                with src:
                    i.type, i.linkname, i.size = tarfile.REGTYPE, "", size
                    r = Reader(src)
                    t.addfile(i, r)
                    done.append((n, size, mtime, r.h.hexdigest(), ""))
        z.stdin.close()
        assert z.wait() == 0 and g.wait() == 0
    return done, gone


def unpack(path, use):
    """Decrypt a pack and call use(member, file object) for each member."""
    g = subprocess.Popen(gpg("-d", str(path)), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    z = subprocess.Popen(["zstd", "-q", "-d", "-c"], stdin=g.stdout, stdout=subprocess.PIPE)
    g.stdout.close()
    with tarfile.open(fileobj=z.stdout, mode="r|", bufsize=1 << 16) as t:
        for m in t:
            use(m, t.extractfile(m) if m.isreg() else None)
    z.stdout.read()
    assert z.wait() == 0 and g.wait() == 0, g.stderr.read()[-300:]


def check(path, files):
    """Every file in the pack must have the size and SHA-256 of the original."""
    want = {n: (size, sha, link) for n, size, _, sha, link in files}
    seen = set()

    def use(m, f):
        size, sha, link = want[m.name]
        if f is None:
            assert m.linkname == link, m.name
        else:
            assert m.size == size and hashlib.file_digest(f, "sha256").hexdigest() == sha, m.name
        seen.add(m.name)

    unpack(path, use)
    assert seen == set(want)


def head(key):
    return aws(
        "s3api",
        "head-object",
        "--bucket",
        bucket(),
        "--key",
        PREFIX + key,
        "--checksum-mode",
        "ENABLED",
    )


def send(path, key):
    """One request with the SHA-256, which S3 checks on arrival; then compare what S3 holds."""
    sha = base64.b64encode(digest(path)).decode()
    for attempt in range(5):
        try:
            aws(
                "s3api",
                "put-object",
                "--bucket",
                bucket(),
                "--key",
                PREFIX + key,
                "--body",
                str(path),
                "--checksum-algorithm",
                "SHA256",
                "--checksum-sha256",
                sha,
            )
            h = head(key)
            assert h["ContentLength"] == path.stat().st_size and h["ChecksumSHA256"] == sha
            return sha, h["ContentLength"]
        except (RuntimeError, AssertionError) as e:
            if attempt == 4:
                raise
            print("again:", key, str(e)[-160:], flush=True)
            time.sleep(5 * 2**attempt)


# ---------------------------------------------------------------- commands
def save(groups):
    private()
    assert KEY.stat().st_mode & 0o077 == 0 and len(KEY.read_text().strip()) >= 64
    WORK.mkdir(exist_ok=True, mode=0o700)
    adopt()
    have, todo, total = newest(journal()), {}, [0, 0]
    for group, n, p, size, mtime in sources():
        if (not groups or group in groups) and (
            n not in have or tuple(have[n][:2]) != (size, mtime)
        ):
            todo.setdefault(group, []).append((n, p, size))
    jobs, now = [], time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for group, items in todo.items():
        part, size = [], 0
        for n, p, s in items:
            if part and (size + s > SIZE or len(part) >= 20000):
                jobs.append((group, part, size))
                part, size = [], 0
            part.append((n, p))
            size += s
        jobs.append((group, part, size))
    raw = sum(j[2] for j in jobs)
    # hospital results on disk first, then the notes, then the working data in memory
    jobs.sort(key=lambda j: (j[0].startswith("ram"), j[0]))
    print(
        f"{sum(len(j[1]) for j in jobs):,} files, {raw / 1e9:,.1f} GB, {len(jobs)} packs",
        flush=True,
    )
    start, failed = time.time(), []
    m = get_context("fork")
    with ProcessPoolExecutor(
        SEND, mp_context=m, initializer=begin, initargs=(m.Semaphore(PACKERS),)
    ) as pool:
        tasks = {pool.submit(one, now, k, *job): (k, *job) for k, job in enumerate(jobs)}
        for t in as_completed(tasks):
            k, group, items, size = tasks[t]
            try:
                sent, gone = t.result()
            except Exception as e:  # noqa: BLE001
                failed.append(f"{group} {k}")
                print("FAILED", group, k, repr(e)[-300:], flush=True)
                continue
            total[0] += size
            total[1] += sent
            s = time.time() - start
            left = (raw - total[0]) / max(total[0], 1) * s / 60
            print(
                f"{time.strftime('%H:%M:%S', time.gmtime())} {group} {k}: {total[0] / 1e9:.1f} of {raw / 1e9:.1f} GB, {total[1] / s / 1e6:.0f} MB/s sent, about {left:.0f} min left"
                + (f"; vanished: {gone}" if gone else ""),
                flush=True,
            )
    manifest()
    print("FAILED PACKS: " + ", ".join(failed) if failed else "all packs are in S3", flush=True)
    sys.exit(bool(failed))


def begin(semaphore):
    global CPU
    CPU = semaphore


def one(now, k, group, items, size):
    """Pack, check and send one group of files; the journal entry is written last."""
    name, tmp = f"packs/{group}/{now}-{k:04d}.tar.zst.gpg", WORK / f"{now}-{k:04d}.gpg"
    try:
        for attempt in range(3):  # a file can change while we read it
            try:
                with CPU:
                    files, gone = pack(items, tmp)
                    check(tmp, files)
                break
            except (AssertionError, OSError, tarfile.TarError):
                if attempt == 2:
                    raise
                time.sleep(5)
        if not files:
            return 0, len(gone)
        sha, sent = send(tmp, name)
        f = STATE / f"{now}-{k:04d}.json"
        f.with_suffix(".part").write_text(
            json.dumps(dict(pack=name, time=f"{now}-{k:04d}", sha256=sha, size=sent, files=files))
        )
        f.with_suffix(".part").replace(f)
        return sent, len(gone)
    finally:
        tmp.unlink(missing_ok=True)


def adopt():
    """Add packs to the journal that another machine or another run has sent."""
    r = aws("s3api", "list-objects-v2", "--bucket", bucket(), "--prefix", PREFIX + "manifest/")
    if not isinstance(r, dict) or not r.get("Contents"):
        return
    known = {p["pack"] for p in journal()}
    rows, packs = remote_manifest()
    files = {p["pack"]: [] for p in packs if p["pack"] not in known}
    for r in rows:
        if r["pack"] in files:
            files[r["pack"]].append(
                [r["path"], int(r["size"]), int(r["mtime_ns"]), r["sha256"], r["link"]]
            )
    for p in packs:
        if p["pack"] in files:
            t = os.path.basename(p["pack"]).split(".")[0]
            (STATE / f"{t}.json").write_text(json.dumps(dict(p, time=t, files=files[p["pack"]])))
    if files:
        print(f"{len(files)} packs from another run added to the journal", flush=True)


def manifest():
    """List of all files, encrypted because names of files can identify hospitals. Named by the time of writing: the last one counts."""
    now, packs = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()), journal()
    text = io.StringIO()
    w = csv.writer(text)
    w.writerow(["path", "size", "mtime_ns", "sha256", "link", "pack"])
    for n, v in sorted(newest(packs).items()):
        w.writerow([n, *v])
    WORK.mkdir(exist_ok=True, mode=0o700)
    z = subprocess.run(
        ["zstd", "-q", "-9", "-c"], input=text.getvalue().encode(), capture_output=True, check=True
    ).stdout
    f = WORK / "manifest"
    subprocess.run(
        gpg("--symmetric", "--cipher-algo", "AES256", "--compress-algo", "none", "-o", str(f)),
        input=z,
        check=True,
    )
    send(f, f"manifest/{now}.csv.zst.gpg")
    f.unlink()
    f = WORK / "packs.json"
    f.write_text(json.dumps([{k: p[k] for k in ("pack", "size", "sha256")} for p in packs]))
    send(f, f"manifest/{now}.packs.json")
    f.unlink()


def fetch(key, path):
    aws("s3", "cp", "--only-show-errors", f"s3://{bucket()}/{PREFIX}{key}", str(path))


def remote_manifest():
    r = aws("s3api", "list-objects-v2", "--bucket", bucket(), "--prefix", PREFIX + "manifest/")
    key = max(o["Key"] for o in r["Contents"] if o["Key"].endswith(".csv.zst.gpg"))[len(PREFIX) :]
    WORK.mkdir(exist_ok=True, mode=0o700)
    f = WORK / "remote_manifest"
    fetch(key, f)
    plain = subprocess.run(gpg("-d", str(f)), capture_output=True, check=True).stdout
    text = subprocess.run(
        ["zstd", "-q", "-d", "-c"], input=plain, capture_output=True, check=True
    ).stdout.decode()
    fetch(key.replace(".csv.zst.gpg", ".packs.json"), f)
    packs = json.loads(f.read_text())
    f.unlink()
    csv.field_size_limit(1 << 24)
    return list(csv.DictReader(io.StringIO(text))), packs


def verify(sample):
    private()
    rows, packs = remote_manifest()

    def same(p):
        h = head(p["pack"])
        return h["ContentLength"] == p["size"] and h["ChecksumSHA256"] == p["sha256"]

    with ThreadPoolExecutor(16) as pool:
        bad = [p["pack"] for p, ok in zip(packs, pool.map(same, packs), strict=True) if not ok]
    print(
        f"{len(rows):,} files in the list, {len(packs)} packs, {sum(p['size'] for p in packs) / 1e9:.1f} GB in S3; wrong packs: {bad or 'none'}",
        flush=True,
    )
    by = {}
    for r in rows:
        by.setdefault(r["pack"], {})[r["path"]] = r

    def real(key):
        f = WORK / f"check-{os.path.basename(key)}"
        fetch(key, f)
        n = [0, 0]

        def use(m, src):
            r = by[key].get(m.name)
            if r is None:  # an older version of a file
                return
            assert (
                (m.linkname == r["link"])
                if src is None
                else (hashlib.file_digest(src, "sha256").hexdigest() == r["sha256"])
            ), m.name
            n[0] += 1
            n[1] += m.size

        unpack(f, use)
        f.unlink()
        assert n[0] == len(by[key])
        return n

    keys = random.sample(sorted(by), min(sample, len(by)))
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(real, keys))
    if keys:
        print(
            f"downloaded and decrypted {len(keys)} packs from S3: {sum(g[0] for g in got):,} files, {sum(g[1] for g in got) / 1e9:.1f} GB, all equal to the originals"
        )
    sys.exit(bool(bad))


def restore(texts, ram, notes, force):
    rows, _ = remote_manifest()
    rows = [r for r in rows if not texts or any(t in r["path"] for t in texts)]
    tops = {"repo": ROOT, "ram": ram, "notes": notes}

    def place(name):
        top, rest = name.split("/", 1)
        p = tops[top] / rest
        assert ".." not in Path(rest).parts
        return p

    want = {}
    for r in rows:
        p = place(r["path"])
        if force or not (p.exists() or p.is_symlink()):
            want.setdefault(r["pack"], {})[r["path"]] = r
    print(
        f"{len(rows):,} files selected, {sum(map(len, want.values())):,} to restore from {len(want)} packs",
        flush=True,
    )

    def one(key):
        f = WORK / f"restore-{os.path.basename(key)}"
        fetch(key, f)
        n = [0]

        def use(m, src):
            r = want[key].get(m.name)
            if r is None:
                return
            p = place(m.name)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.name + ".restoring")
            if src is None:
                tmp.symlink_to(m.linkname)
            else:
                h = hashlib.sha256()
                with open(tmp, "wb") as out:
                    while b := src.read(1 << 20):
                        h.update(b)
                        out.write(b)
                assert h.hexdigest() == r["sha256"], m.name
                os.utime(tmp, ns=(int(r["mtime_ns"]),) * 2)
                tmp.chmod(m.mode & 0o777)
            tmp.replace(p)
            n[0] += 1

        unpack(f, use)
        f.unlink()
        assert n[0] == len(want[key]), key
        print("restored", key, n[0], flush=True)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, want))
    print("complete")


def option(args, name, default):
    if name in args:
        k = args.index(name)
        value = Path(args[k + 1])
        del args[k : k + 2]
        return value
    return default


if __name__ == "__main__":
    os.umask(0o077)
    what, rest = sys.argv[1], sys.argv[2:]
    if what == "save":
        save(rest)
    elif what == "verify":
        verify(int(rest[0]) if rest else 0)
    elif what == "list":
        for r in remote_manifest()[0]:
            if not rest or rest[0] in r["path"]:
                print(r["size"], r["path"])
    elif what == "restore":
        force = "--force" in rest
        rest = [r for r in rest if r != "--force"]
        ram, notes = option(rest, "--ram", RAM), option(rest, "--notes", NOTES)
        restore(rest, ram, notes, force)
    else:
        sys.exit(__doc__)
