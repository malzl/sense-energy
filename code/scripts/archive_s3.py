"""Move finished experiment folders to the private London bucket, and bring them back.

    python archive_s3.py sync     copy every file, S3 checks the SHA-256 on arrival; can be repeated
    python archive_s3.py verify   compare S3 with the local files (all checksums, sizes and a sample of real downloads)
    python archive_s3.py delete   verify each file again, then remove the local copy
    python archive_s3.py restore [PATH]   download everything, or what starts with PATH, and check it

The list of files with sizes and checksums is results/experiments/icml_archive_2026-12-23.csv (also in the bucket).
The folders hold readings and forecasts by hospital: the bucket must stay private, and the list must not be published.
"""

import base64
import csv
import hashlib
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/experiments"
PRIV = BASE / "clinical_review/profiles/rolling/private"
FOLDERS = ["icml_path_pilots", "icml_spans/local", "icml_scout/tomography"]
PREFIX = "icml-archive/2026-12-23/"
LIST = BASE / "icml_archive_2026-12-23.csv"


def connect():
    sys.path.append(str(PRIV / "s3env"))
    import boto3
    from botocore.config import Config

    s = boto3.Session(profile_name="eomer-nicolas", region_name="eu-west-2")
    client = s.client(
        "s3", config=Config(retries={"mode": "standard", "max_attempts": 6}, max_pool_connections=8)
    )
    scope = dict(
        Bucket=(PRIV / "forecast_bucket").read_text().strip(),
        ExpectedBucketOwner=s.client("sts").get_caller_identity()["Account"],
    )
    block = client.get_public_access_block(**scope)["PublicAccessBlockConfiguration"]
    assert len(block) == 4 and all(block.values()), "the bucket is not private"
    return client, scope


def digest(path):
    with open(path, "rb") as f:
        return base64.b64encode(hashlib.file_digest(f, "sha256").digest()).decode()


def local():
    return sorted(
        p for d in FOLDERS for p in (BASE / d).rglob("*") if p.is_file() and not p.is_symlink()
    )


def remote(client, scope, name):
    """(size, SHA-256) of the object, or None."""
    try:
        h = client.head_object(**scope, Key=PREFIX + name, ChecksumMode="ENABLED")
    except client.exceptions.ClientError as e:
        if e.response["ResponseMetadata"]["HTTPStatusCode"] == 404:
            return None
        raise
    return h["ContentLength"], h.get("ChecksumSHA256")


def each(work, items):
    done, size, tic = 0, 0, time.time()
    with ThreadPoolExecutor(4) as pool:
        for n in pool.map(work, items):
            done, size = done + 1, size + n
            if done % 400 == 0 or done == len(items):
                print(
                    f"{done} of {len(items)} files, {size / 2**30:.1f} GB, {time.time() - tic:.0f} s",
                    flush=True,
                )


def main():
    os.umask(0o077)
    step = sys.argv[1]
    client, scope = connect()
    if step == "sync":
        rows = {}

        def work(p):
            name, size, sha = str(p.relative_to(BASE)), p.stat().st_size, digest(p)
            if remote(client, scope, name) != (size, sha):
                with open(p, "rb") as f:
                    client.put_object(
                        **scope,
                        Key=PREFIX + name,
                        Body=f,
                        ChecksumSHA256=sha,
                        ServerSideEncryption="AES256",
                    )
            assert remote(client, scope, name) == (size, sha), name
            rows[name] = (name, size, int(p.stat().st_mtime), sha)
            return size

        each(work, local())
        with open(LIST, "w", newline="") as f:
            csv.writer(f).writerows(
                [("path", "bytes", "modified", "sha256"), *(rows[k] for k in sorted(rows))]
            )
        client.put_object(
            **scope, Key=PREFIX + LIST.name, Body=LIST.read_bytes(), ServerSideEncryption="AES256"
        )
        print("SYNC COMPLETE", len(rows), flush=True)
        return
    with open(LIST) as f:
        known = {r["path"]: (int(r["bytes"]), r["sha256"]) for r in csv.DictReader(f)}
    if step in ("verify", "delete"):
        files = local()
        extra = [p for p in files if str(p.relative_to(BASE)) not in known]
        assert not extra, f"{len(extra)} local files are not in the list"

        def check(p):
            name = str(p.relative_to(BASE))
            assert (p.stat().st_size, digest(p)) == known[name] == remote(client, scope, name), name
            if step == "delete":
                p.unlink()
            return known[name][0]

        if step == "verify":
            assert len(files) == len(known), "local files are missing"
            names = sorted(known, key=lambda k: known[k][0])
            for name in random.Random(1).sample(names, 40) + names[-2:]:
                body = client.get_object(**scope, Key=PREFIX + name)["Body"]
                h = hashlib.sha256()
                for part in body.iter_chunks(2**22):
                    h.update(part)
                assert base64.b64encode(h.digest()).decode() == known[name][1], name
            print("42 downloads are identical, among them the two largest files", flush=True)
        each(check, files)
        if step == "delete":
            for d in FOLDERS:
                for q in sorted((BASE / d).rglob("*"), reverse=True):
                    q.rmdir()
                (BASE / d).rmdir()
        print(step.upper(), "COMPLETE", len(files), flush=True)
    elif step == "restore":
        start = sys.argv[2] if len(sys.argv) > 2 else ""

        def fetch(name):
            p = BASE / name
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                part = p.with_name(p.name + ".part")
                client.download_file(scope["Bucket"], PREFIX + name, str(part))
                assert digest(part) == known[name][1], name
                part.replace(p)
            return known[name][0]

        each(fetch, [k for k in sorted(known) if k.startswith(start)])
        print("RESTORE COMPLETE", flush=True)


if __name__ == "__main__":
    main()
