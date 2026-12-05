"""Offline data identity, canonical choices and prompt blinding checks."""
import copy
import io
import json
import zipfile

import pytest

from capacity_qwen import openbookqa_data as data


def official_row():
    return {"id": "test-1", "question": {"stem": "Which material conducts electricity?", "choices": [
        {"label": "D", "text": "dry wood"}, {"label": "B", "text": "copper"},
        {"label": "A", "text": "rubber"}, {"label": "C", "text": "plastic"}]}, "answerKey": "B"}


def fixture_archive(monkeypatch, row=None):
    raw = (json.dumps(row or official_row()) + "\n").encode()
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr(f"{data.RELEASE}/Data/Main/test.jsonl", raw)
        archive.writestr("../../outside.txt", b"must not be extracted")
    blob = output.getvalue()
    monkeypatch.setattr(data, "ARCHIVE_SHA256", data.sha256(blob))
    monkeypatch.setattr(data, "SPLITS", {"test": {"member": "test.jsonl", "count": 1, "raw_sha256": data.sha256(raw)}})
    monkeypatch.setattr(data, "_fetch_archive", lambda: blob)
    return blob


def test_normalize_canonicalizes_labels_without_changing_text():
    row = official_row()
    row["question"]["choices"][0]["text"] = "  dry wood  "
    normalized = data.normalize_row(row)
    assert [c["label"] for c in normalized["choices"]] == list("ABCD")
    assert normalized["choices"][3]["text"] == "  dry wood  "
    assert normalized["answer_key"] == "B"


def test_prompt_ignores_answer_and_gold_auxiliary_fields():
    row = data.normalize_row(official_row())
    prompt = data.build_prompt(row)
    changed = copy.deepcopy(row)
    changed.update(answer_key="D", fact1="SECRET_GOLD_FACT", answer_explanation="SECRET_REASON")
    assert data.build_prompt(changed) == prompt
    changed.pop("answer_key")
    assert data.build_prompt(changed) == prompt
    assert "SECRET" not in prompt
    for choice in row["choices"]:
        assert f"{choice['label']}. {choice['text']}" in prompt


@pytest.mark.parametrize("change", ["duplicate", "invalid", "missing", "answer", "empty"])
def test_malformed_official_rows_are_rejected(change):
    row = official_row()
    if change == "duplicate":
        row["question"]["choices"][0]["label"] = "A"
    elif change == "invalid":
        row["question"]["choices"][0]["label"] = "E"
    elif change == "missing":
        row["question"]["choices"].pop()
    elif change == "answer":
        row["answerKey"] = "E"
    else:
        row["question"]["stem"] = " "
    with pytest.raises(ValueError):
        data.normalize_row(row)


def test_duplicate_ids_are_rejected():
    line = json.dumps(official_row())
    with pytest.raises(ValueError, match="Duplicate question id"):
        data.normalize_jsonl((line + "\n" + line).encode())


def test_prepare_roundtrip_and_verified_cache_never_redownloads(tmp_path, monkeypatch):
    fixture_archive(monkeypatch)
    directory = tmp_path / "dataset"
    manifest = data.prepare_dataset(directory, splits=["test"])
    rows, metadata = data.load_dataset(directory)
    assert rows == [data.normalize_row(official_row())]
    assert metadata["num_examples"] == metadata["full_split_size"] == 1
    assert metadata["sha256"] == manifest["splits"]["test"]["sha256"]
    assert metadata["gold_facts_in_prompt"] is False
    assert not (tmp_path / "outside.txt").exists()
    monkeypatch.setattr(data, "_fetch_archive", lambda: pytest.fail("Verified cache unexpectedly downloaded"))
    assert data.prepare_dataset(directory, splits=["test"]) == manifest


def test_archive_identity_rejects_unpinned_download(tmp_path, monkeypatch):
    fixture_archive(monkeypatch)
    monkeypatch.setattr(data, "_fetch_archive", lambda: b"wrong archive")
    with pytest.raises(ValueError, match="archive SHA256 mismatch"):
        data.prepare_dataset(tmp_path, splits=["test"])


def test_changed_answer_cannot_be_hidden_by_editing_manifest_hash(tmp_path, monkeypatch):
    fixture_archive(monkeypatch)
    data.prepare_dataset(tmp_path, splits=["test"])
    path = tmp_path / "test.jsonl"
    altered = json.loads(path.read_text())
    altered["answer_key"] = "D"
    path.write_bytes(data.encode_rows([altered]))
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["splits"]["test"]["sha256"] = data.sha256(path.read_bytes())
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="normalized data SHA256/content mismatch"):
        data.load_dataset(tmp_path)


def test_changed_original_bytes_are_rejected(tmp_path, monkeypatch):
    fixture_archive(monkeypatch)
    data.prepare_dataset(tmp_path, splits=["test"])
    with (tmp_path / "raw" / "test.jsonl").open("ab") as handle:
        handle.write(b"\n")
    with pytest.raises(ValueError, match="original data SHA256 mismatch"):
        data.load_dataset(tmp_path)


def test_bad_split_and_revision_are_rejected(tmp_path, monkeypatch):
    fixture_archive(monkeypatch)
    data.prepare_dataset(tmp_path, splits=["test"])
    with pytest.raises(ValueError, match="Unsupported split"):
        data.load_dataset(tmp_path, "all")
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["revision"] = "untracked"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unexpected revision"):
        data.load_dataset(tmp_path)
