import hashlib
import json
import threading

import pytest

from capacity_qwen.range_download import _marker_identity, _part_valid, validate_content_range
import capacity_qwen.range_download as downloader


def test_content_range_must_exactly_match_request_and_total():
    validate_content_range("bytes 1024-2047/4096", 1024, 2047, 4096)
    for header in [None, "bytes 0-1023/4096", "bytes 1024-2047/8192", "bytes 1024-2047/*",
                   "bytes */4096", "bytes 1024-2048/4096"]:
        with pytest.raises(ValueError):
            validate_content_range(header, 1024, 2047, 4096)


def test_resume_rejects_corruption_and_mismatched_markers(tmp_path):
    part = tmp_path / "chunk.bin"
    part.write_bytes(b"abcd")
    marker = part.with_suffix(".json")
    assert not _part_valid(part, 0, 3)
    metadata = {**_marker_identity(0, 3), "sha256": hashlib.sha256(b"abcd").hexdigest()}
    marker.write_text(json.dumps(metadata), encoding="utf-8")
    assert _part_valid(part, 0, 3)
    part.write_bytes(b"abce")
    assert not _part_valid(part, 0, 3)
    part.write_bytes(b"abcd")
    assert not _part_valid(part, 1, 4)
    metadata["url"] = "https://example.com/different-revision"
    marker.write_text(json.dumps(metadata), encoding="utf-8")
    assert not _part_valid(part, 0, 3)


def test_range_fetch_streams_checksums_and_skips_valid_completed_part(tmp_path, monkeypatch):
    calls = []

    class Response:
        status_code = 206
        headers = {"Content-Range": f"bytes 0-3/{downloader.SHARD_BYTES}", "Content-Length": "4"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_content(self, **kwargs):
            return iter([b"ab", b"cd"])

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, *args, **kwargs):
            calls.append(kwargs["headers"]["Range"])
            return Response()

    monkeypatch.setattr(downloader.requests, "Session", Session)
    part = tmp_path / "chunk.bin"
    assert downloader._fetch_part(part, 0, 3, 0, threading.Event()) == (4, False)
    assert part.read_bytes() == b"abcd"
    assert downloader._fetch_part(part, 0, 3, 0, threading.Event()) == (4, True)
    assert calls == ["bytes=0-3"]
    assert _part_valid(part, 0, 3)
