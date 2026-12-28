"""Private archive of frozen *outputs only*. Never upload a file from disk.

Cloud objects have random-looking names and carry only lossless arrays of model
quantiles (half-hour profile, and C3's three daily predictions). Site order is
permuted independently per object. Receipt, mapping, levels, revision, errors
and all information from meters stay on this machine. CPU models use local
replay, including persistence which can trivially reveal the last reading.
"""

import argparse
import base64
import hashlib
import hmac
import io
import os
import secrets
import shutil
import sys
import time
from functools import lru_cache

import numpy as np
import pyarrow as pa
from cadence_scores import path_for, schema
from dispatch import COV, DAILY, SPECS, plan
from grid import PRIV, H, load
from stream import RAM

STATE = PRIV / "output_receipts"
REGION = "eu-west-2"
ACCOUNT_PROFILE = "eomer-nicolas"
SALT = PRIV / "output_key"
VERSION = "q1"
GIB = 2**30


def encode(q):
    """Delta of float bit patterns, then byte planes. No rounding."""
    if q.dtype != np.dtype("<f4"):
        raise ValueError("Expected float32 output")
    delta = np.diff(q.view("<u4"), axis=-1, prepend=np.uint32(0))
    plane = delta.reshape(-1, q.shape[-1]).T.copy().ravel().view("u1").reshape(-1, 4).T.copy()
    return np.frombuffer(pa.compress(plane, codec="zstd"), dtype="u1")


def decode(buf, shape):
    raw = pa.decompress(buf, decompressed_size=int(4 * np.prod(shape)), codec="zstd")
    by = np.frombuffer(raw, dtype="u1").reshape(4, -1).T.copy()
    delta = by.view("<u4").reshape(shape[-1], -1).T.reshape(shape)
    return np.cumsum(delta, dtype="<u4", axis=-1).view("<f4")


def payload(q, daily, perm):
    """The ONLY outbound payload constructor. No kwargs, metadata or source file paths."""
    if len(perm) not in (31, 77) or q.shape not in ((len(perm), H, 103), (len(perm), H, 21)):
        raise ValueError("Not a native profile")
    if (q.shape[-1] == 103) != (daily is not None):
        raise ValueError("Wrong set of forecast heads")
    body = io.BytesIO()
    if daily is not None:
        if daily.shape != (len(perm), 7, 3, 103):
            raise ValueError("Not a daily forecast")
        np.savez(body, profile=encode(q[perm]), daily=encode(daily[perm]))
    else:
        np.savez(body, profile=encode(q[perm]))
    return body.getvalue()


def unpack(body, perm, levels):
    inverse = np.argsort(perm)
    with np.load(io.BytesIO(body), allow_pickle=False) as f:
        expected = {"profile", "daily"} if levels == 103 else {"profile"}
        if set(f.files) != expected:
            raise ValueError("Unexpected object schema")
        q = decode(f["profile"], (len(perm), H, levels))[inverse]
        daily = decode(f["daily"], (len(perm), 7, 3, 103))[inverse] if levels == 103 else None
    return q, daily


def checksum(body):
    return base64.b64encode(hashlib.sha256(body).digest()).decode("ascii")


def connect():
    sys.path.append(str(PRIV / "s3env"))
    import boto3
    from botocore.config import Config

    s = boto3.Session(profile_name=ACCOUNT_PROFILE, region_name=REGION)
    client = s.client("s3", config=Config(retries={"mode": "standard", "max_attempts": 5}))
    bucket = (PRIV / "forecast_bucket").read_text().strip()
    if bucket != "research-b8090c8408b701":
        raise RuntimeError("Unknown destination")
    scope = dict(
        Bucket=bucket, ExpectedBucketOwner=s.client("sts").get_caller_identity()["Account"]
    )
    settings = client.get_public_access_block(**scope)["PublicAccessBlockConfiguration"]
    if len(settings) != 4 or not all(settings.values()):
        raise RuntimeError("Private bucket protections missing")
    if (
        client.get_bucket_ownership_controls(**scope)["OwnershipControls"]["Rules"][0][
            "ObjectOwnership"
        ]
        != "BucketOwnerEnforced"
    ):
        raise RuntimeError("Bucket ownership controls")
    return client, scope


def send(client, scope, name, body, readback):
    digest = checksum(body)
    obj = dict(**scope, Key=name)
    try:
        client.put_object(
            **obj,
            Body=body,
            ChecksumSHA256=digest,
            ServerSideEncryption="AES256",
            ContentType="application/octet-stream",
            IfNoneMatch="*",
        )
    except client.exceptions.ClientError as error:
        if error.response["ResponseMetadata"]["HTTPStatusCode"] != 412:
            raise
    head = client.head_object(**obj, ChecksumMode="ENABLED")
    if (
        head["ContentLength"] != len(body)
        or head.get("ChecksumSHA256") != digest
        or head.get("ServerSideEncryption") != "AES256"
    ):
        raise RuntimeError("S3 receipt failed verification")
    if readback and client.get_object(**obj)["Body"].read() != body:
        raise RuntimeError("Remote forecast bytes differ")
    return digest


@lru_cache(maxsize=2)
def cohort(visit):
    a = load("visit" if visit else "main")
    return set(a["anchors"]), a["split"]


def archive(client, scope, key, b, d, readback=False):
    """Wait for both local scoring passes before accepting an issue."""
    receipt = STATE / key / str(b) / f"{d:02d}.npz"
    src = RAM / "native" / key / str(b) / receipt.name
    if receipt.is_file():
        return True
    visit = key in COV
    dates, split = cohort(visit)
    if not src.is_file():
        return False
    if key not in DAILY or SPECS[key][3] != "local" or d not in (0, 12, 24, 36):
        raise ValueError("Only active local frozen forecasts can be archived")
    local = {}
    for full in [True, False] if b in dates else [True]:
        score = path_for(key, b, d, full)
        if not score.is_file():
            return False
        with np.load(score, allow_pickle=False) as f:
            if int(f["origin"]) != b + d or (not full and not np.array_equal(f["split"], split)):
                raise ValueError("Score belongs to another issue or split")
            local["error_full" if full else "error_test"] = f["residual"]
    if shutil.disk_usage(PRIV).free < 12 * GIB:
        raise OSError("Local error archive reserve")
    revision, p = schema(SPECS[key][0])
    with np.load(src, allow_pickle=False) as f:
        fields = {"q", "p", "origin", "revision"} | ({"daily"} if len(p) == 103 else set())
        if set(f.files) != fields or int(f["origin"]) != b + d or f["revision"].item() != revision:
            raise ValueError("Unrecognised forecast")
        np.testing.assert_array_equal(f["p"], p)
        q = f["q"]
        daily = f["daily"] if "daily" in fields else None
    if q.shape != (31 if visit else 77, H, len(p)):
        raise ValueError("Wrong cohort or output grid")
    for mat in [q] if daily is None else [q, daily]:
        rows = mat.reshape(len(q), -1)
        if not np.all(np.isnan(rows).all(1) | (np.isfinite(rows).all(1) & (rows >= 0).all(1))):
            raise ValueError("Invalid prediction")
        if np.any(mat[..., 1:] < mat[..., :-1]):
            raise ValueError("Unordered predictions")
    tag = hmac.new(SALT.read_bytes(), f"{VERSION}/{key}/{b}/{d}".encode(), hashlib.sha512).digest()
    perm = np.random.default_rng(int.from_bytes(tag[32:], "big")).permutation(len(q))
    name = VERSION + "/" + tag[:32].hex()
    body = payload(q, daily, perm)
    # Verify a bit-exact round trip before any network call.
    q2, d2 = unpack(body, perm, len(p))
    if q2.tobytes() != q.tobytes() or (daily is not None and d2.tobytes() != daily.tobytes()):
        raise RuntimeError("Codec is not lossless")
    digest = send(client, scope, name, body, readback)
    # Everything below is local. In particular neither residuals nor forecast
    # issue, identifying keys, probabilities or the shuffle ever leave here.
    receipt.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = receipt.with_suffix(".part.npz")
    np.savez_compressed(
        tmp,
        **local,
        origin=b + d,
        p=p,
        revision=revision,
        perm=perm,
        name=name,
        checksum=digest,
        nbytes=len(body),
        split=split,
    )
    tmp.replace(receipt)
    return True


def restore(client, scope, key, b, d):
    receipt = STATE / key / str(b) / f"{d:02d}.npz"
    with np.load(receipt, allow_pickle=False) as f:
        body = client.get_object(**scope, Key=f["name"].item())["Body"].read()
        if checksum(body) != f["checksum"].item():
            raise ValueError("Incorrect checksum")
        q, daily = unpack(body, f["perm"], len(f["p"]))
        out = {k: f[k] for k in ("origin", "p", "revision")}
    out["q"] = q
    if daily is not None:
        out["daily"] = daily
    return out


def release_working_copy(key, b, d):
    """Evict only our volatile, verified copy. No input data are removed."""
    src = RAM / "native" / key / str(b) / f"{d:02d}.npz"
    if not src.is_file() or shutil.disk_usage(RAM).free > 215 * GIB:
        return
    receipt = STATE / key / str(b) / src.name
    if not receipt.is_file() or not path_for(key, b, d, True).is_file():
        return
    if b in cohort(key in COV)[0] and not path_for(key, b, d, False).is_file():
        return
    with np.load(receipt, allow_pickle=False) as f:
        if int(f["origin"]) != b + d or not f["checksum"].item():
            return
    src.with_suffix(".verified").touch()
    src.unlink()


def jobs():
    # Visit test dates first within each frequency, then earlier records.
    for full in (False, True):
        for key, b, stride in plan(full):
            if full and b in cohort(key in COV)[0]:
                continue
            for d in range(0, 48, stride):
                if full or stride == 48 or d % (stride * 2):
                    yield key, b, d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if not (RAM / "repair" / "ready").is_file():
        raise RuntimeError("Complete the split audit first")
    if not SALT.is_file():
        if STATE.is_dir():
            raise RuntimeError("Missing local shuffle key")
        with SALT.open("xb") as f:
            f.write(secrets.token_bytes(32))
    work = list(jobs())
    if len(set(work)) != len(work):
        raise RuntimeError("Duplicate issue")
    print(time.strftime("%FT%TZ", time.gmtime()), "Archive profile", ACCOUNT_PROFILE, flush=True)
    client = None
    errors = 0
    readback = True
    while True:
        try:
            if client is None:
                client, scope = connect()
            done = 0
            for key, b, d in work:
                old = (STATE / key / str(b) / f"{d:02d}.npz").is_file()
                if not archive(client, scope, key, b, d, readback):
                    continue
                done += 1
                if not old and (readback or done % 50 == 0):
                    print(
                        time.strftime("%FT%TZ", time.gmtime()),
                        "verified",
                        done,
                        "of",
                        len(work),
                        key,
                        b,
                        d,
                        flush=True,
                    )
                if not old:
                    readback = False
                if args.smoke:
                    obj = restore(client, scope, key, b, d)
                    with np.load(RAM / "native" / key / str(b) / f"{d:02d}.npz") as src:
                        for k in obj:
                            assert obj[k].tobytes() == src[k].tobytes()
                    print(
                        "PASS remote readback of all forecast heads and local reconstruction",
                        flush=True,
                    )
                    return
                if args.watch:
                    release_working_copy(key, b, d)
            print("Verified", done, "of", len(work), flush=True)
            if args.smoke:
                raise RuntimeError("No outputs ready")
            if not args.watch or done == len(work):
                return
            errors = 0
            time.sleep(60)
        except Exception as exc:
            if not args.watch:
                raise
            errors += 1
            print(
                time.strftime("%FT%TZ", time.gmtime()),
                "Paused",
                type(exc).__name__,
                str(exc)[:160],
                flush=True,
            )
            client = None
            time.sleep(min(600, 30 * errors))


if __name__ == "__main__":
    main()
