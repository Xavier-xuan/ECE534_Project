"""Resumable, SHA-256-verified HTTP Range download of the pinned first shard.

This fallback uses a separate cache directory and never touches Hugging Face
download locks or incomplete blobs. Each completed chunk has its own checksum
marker. The assembled file is published only after the official size/hash match.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
import uuid

import requests

from . import MODEL_ID, MODEL_REVISION

SHARD_NAME = "model-00001-of-00016.safetensors"
SHARD_BYTES = 3_999_417_504
SHARD_SHA256 = "454e77b346a61bfb201d54df60e15158838cf930617ee135113556204f2802b5"
RESOLVE_URL = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{SHARD_NAME}"
_RANGE_RE = re.compile(r"bytes (\d+)-(\d+)/(\d+)\Z")


def validate_content_range(value: str | None, start: int, end: int, total: int) -> None:
    """Reject ignored ranges, shifted ranges, and changed upstream file sizes."""
    match = _RANGE_RE.fullmatch(value or "")
    if not match or tuple(map(int, match.groups())) != (start, end, total):
        raise ValueError(f"Content-Range mismatch: expected bytes {start}-{end}/{total}, got {value!r}")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for data in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def verify_shard(path: str | Path) -> bool:
    path = Path(path)
    return path.is_file() and path.stat().st_size == SHARD_BYTES and file_sha256(path) == SHARD_SHA256


def _marker_identity(start: int, end: int) -> dict:
    return {"version": 1, "url": RESOLVE_URL, "total": SHARD_BYTES,
            "start": start, "end": end, "size": end - start + 1}


def _part_valid(path: Path, start: int, end: int) -> bool:
    marker = path.with_suffix(".json")
    if not path.is_file() or not marker.is_file():
        return False
    try:
        metadata = json.loads(marker.read_text(encoding="utf-8"))
        expected = _marker_identity(start, end)
        if any(metadata.get(key) != value for key, value in expected.items()):
            return False
        return path.stat().st_size == expected["size"] and file_sha256(path) == metadata.get("sha256")
    except (OSError, ValueError, TypeError):
        return False


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _fetch_part(path: Path, start: int, end: int, retries: int, stop: threading.Event) -> tuple[int, bool]:
    if _part_valid(path, start, end):
        return end - start + 1, True
    expected = end - start + 1
    last_error = None
    # Session per worker call: requests.Session is not shared between threads.
    with requests.Session() as session:
        for attempt in range(retries + 1):
            if stop.is_set():
                raise RuntimeError("Download cancelled")
            temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
            try:
                headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
                           "User-Agent": "capacity-aware-qwen3/1.0"}
                # Distinct query keys avoid intermediary caches reusing a response
                # generated for another requested byte range.
                params = {"download": "true", "range_start": start, "range_end": end}
                with session.get(RESOLVE_URL, headers=headers, params=params,
                                 stream=True, timeout=(25, 120)) as response:
                    if response.status_code != 206:
                        raise ValueError(f"HTTP {response.status_code}; server must return 206 Partial Content")
                    validate_content_range(response.headers.get("Content-Range"), start, end, SHARD_BYTES)
                    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                        raise ValueError("Compressed HTTP Range response is unsupported")
                    length = response.headers.get("Content-Length")
                    if length is not None and int(length) != expected:
                        raise ValueError(f"Content-Length mismatch: {length} != {expected}")
                    digest = hashlib.sha256()
                    count = 0
                    with temporary.open("wb") as handle:
                        for data in response.iter_content(chunk_size=1024 * 1024):
                            if stop.is_set():
                                raise RuntimeError("Download cancelled")
                            if not data:
                                continue
                            count += len(data)
                            if count > expected:
                                raise ValueError("Range response exceeded requested length")
                            handle.write(data)
                            digest.update(data)
                        handle.flush()
                        os.fsync(handle.fileno())
                    if count != expected:
                        raise ValueError(f"Truncated range response: {count} != {expected}")
                os.replace(temporary, path)
                _atomic_json(path.with_suffix(".json"), {**_marker_identity(start, end), "sha256": digest.hexdigest()})
                return expected, False
            except (requests.RequestException, OSError, ValueError) as error:
                last_error = error
                if attempt < retries:
                    stop.wait(min(8, 2 ** attempt))
            finally:
                temporary.unlink(missing_ok=True)
    raise RuntimeError(f"Range {start}-{end} failed after {retries + 1} attempts: {last_error}") from last_error


def download_shard(destination: str | Path = Path("cache/range") / SHARD_NAME, *,
                   workers: int = 4, chunk_mib: int = 16, retries: int = 5) -> Path:
    """Download/verify the fixed official shard; completed chunks resume safely."""
    if not 1 <= workers <= 4:
        raise ValueError("workers must be between 1 and 4")
    if not 1 <= chunk_mib <= 64 or retries < 0:
        raise ValueError("chunk_mib must be 1..64 and retries nonnegative")
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if verify_shard(destination):
        print(f"Already verified: {destination}", flush=True)
        return destination
    parts_dir = destination.parent / (destination.name + ".parts")
    parts_dir.mkdir(parents=True, exist_ok=True)
    chunk_bytes = chunk_mib * 1024 * 1024
    ranges = [(start, min(SHARD_BYTES - 1, start + chunk_bytes - 1))
              for start in range(0, SHARD_BYTES, chunk_bytes)]
    # Byte-offset names also preserve valid chunks if the caller later changes
    # chunk size: only exact matching start/end markers are reused.
    paths = [parts_dir / f"{start:012d}-{end:012d}.bin" for start, end in ranges]
    stop = threading.Event()
    completed = 0
    started = time.monotonic()
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="shard-range")
    futures = {}
    try:
        for path, (start, end) in zip(paths, ranges):
            futures[executor.submit(_fetch_part, path, start, end, retries, stop)] = path
        for future in as_completed(futures):
            size, resumed = future.result()
            completed += size
            elapsed = max(.001, time.monotonic() - started)
            print(f"{completed / SHARD_BYTES:6.1%}  {completed / (1024**3):.3f}/{SHARD_BYTES / (1024**3):.3f} GiB"
                  f"  {completed / (1024**2) / elapsed:.1f} MiB/s  {'resume' if resumed else 'download'}", flush=True)
    except BaseException:
        stop.set()
        for future in futures:
            future.cancel()
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    assembled = destination.with_name(destination.name + ".assembling")
    try:
        digest = hashlib.sha256()
        count = 0
        with assembled.open("wb") as handle:
            for path in paths:
                with path.open("rb") as part:
                    for data in iter(lambda: part.read(4 * 1024 * 1024), b""):
                        handle.write(data)
                        digest.update(data)
                        count += len(data)
            handle.flush()
            os.fsync(handle.fileno())
        actual_hash = digest.hexdigest()
        if count != SHARD_BYTES or actual_hash != SHARD_SHA256:
            raise ValueError(f"Official shard verification failed: bytes={count}; sha256={actual_hash}")
        os.replace(assembled, destination)
    finally:
        assembled.unlink(missing_ok=True)
    print(f"Verified official SHA-256: {SHARD_SHA256}\nSaved: {destination}", flush=True)
    return destination


def install_into_snapshot(shard: str | Path, snapshot: str | Path) -> Path:
    """Copy a verified shard into an existing pinned snapshot, atomically."""
    shard, snapshot = Path(shard).resolve(), Path(snapshot).resolve()
    if snapshot.name != MODEL_REVISION or not (snapshot / "config.json").is_file():
        raise ValueError("snapshot must be an existing directory for the exact pinned revision")
    if not verify_shard(shard):
        raise ValueError("Source shard does not match the official size and SHA-256")
    target = snapshot / SHARD_NAME
    if target == shard or verify_shard(target):
        return target
    temporary = target.with_name(target.name + f".{uuid.uuid4().hex}.tmp")
    try:
        shutil.copyfile(shard, temporary)
        if not verify_shard(temporary):
            raise ValueError("Snapshot copy verification failed")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Installed verified shard: {target}", flush=True)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path("cache/range") / SHARD_NAME)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-mib", type=int, default=16)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--install-snapshot", type=Path,
                        help="Optional existing pinned HF snapshot directory to receive the verified file")
    args = parser.parse_args()
    shard = download_shard(args.destination, workers=args.workers, chunk_mib=args.chunk_mib, retries=args.retries)
    if args.install_snapshot:
        install_into_snapshot(shard, args.install_snapshot)


if __name__ == "__main__":
    main()
