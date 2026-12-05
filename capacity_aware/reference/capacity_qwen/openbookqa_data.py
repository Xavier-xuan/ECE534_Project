"""Pinned official OpenBookQA main splits, prepared once for offline evaluation.

The official repository downloads a versioned AllenAI archive, rather than
storing Data/Main in git. This module pins that release AND archive/member
SHA256 hashes. Only Main data is read; Additional gold facts are never used.
No Hugging Face datasets/pyarrow dependency or remote dataset code is needed.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen
import zipfile

ROOT = Path(__file__).resolve().parent.parent
RELEASE = "OpenBookQA-V1-Sep2018"
SOURCE_URL = "https://s3-us-west-2.amazonaws.com/ai2-website/data/OpenBookQA-V1-Sep2018.zip"
SOURCE_DOCUMENTATION = "https://github.com/allenai/OpenBookQA/blob/main/scripts/download_and_prepare_data.sh"
ARCHIVE_SHA256 = "82368cf05df2e3b309c17d162e10b888b4d768fad6e171e0a041954c8553be46"
SPLITS = {
    "validation": {"member": "dev.jsonl", "count": 500,
                   "raw_sha256": "a08f720be757a0f0b6aaf8e1e1162c2b05a882c9c031d2559ba3d5467d023466"},
    "test": {"member": "test.jsonl", "count": 500,
             "raw_sha256": "feb2bd9bfa6161dca4c44ce90e51e8cdada83eb5061407fcdc5005e44aaf2313"},
    "train": {"member": "train.jsonl", "count": 4957,
              "raw_sha256": "388ce25926fa33b573ba6556d7245a6185f612dedf919871b6acb9340c8497a5"},
}
LABELS = ("A", "B", "C", "D")


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty text")
    return value


def normalize_row(row):
    """Normalize an official Main row, preserving question/choice text exactly."""
    if not isinstance(row, dict):
        raise ValueError("Every dataset row must be an object")
    question = row.get("question")
    if not isinstance(question, dict):
        raise ValueError("Expected official question object with stem and choices")
    choices = question.get("choices")
    if not isinstance(choices, list) or len(choices) != 4:
        raise ValueError("Expected exactly four choices")
    by_label = {}
    for choice in choices:
        if not isinstance(choice, dict) or choice.get("label") not in LABELS:
            raise ValueError("Choice labels must be A/B/C/D")
        label = choice["label"]
        if label in by_label:
            raise ValueError("Duplicate choice label")
        by_label[label] = _text(choice.get("text"), "choice text")
    if set(by_label) != set(LABELS):
        raise ValueError("Expected each A/B/C/D label exactly once")
    answer = row.get("answerKey")
    if not isinstance(answer, str) or answer.strip() not in LABELS:
        raise ValueError("answerKey must identify one of A/B/C/D")
    return {"id": _text(row.get("id"), "id"),
            "question": _text(question.get("stem"), "question stem"),
            "choices": [{"label": label, "text": by_label[label]} for label in LABELS],
            "answer_key": answer.strip()}


def normalize_jsonl(raw):
    rows, seen = [], set()
    for line_number, line in enumerate(raw.decode("utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = normalize_row(json.loads(line))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid dataset row at line {line_number}: {exc}") from exc
        if row["id"] in seen:
            raise ValueError(f"Duplicate question id: {row['id']}")
        seen.add(row["id"])
        rows.append(row)
    if not rows:
        raise ValueError("Dataset split is empty")
    return rows


def encode_rows(rows):
    return ("\n".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows) + "\n").encode("utf-8")


def build_prompt(row):
    """Build a question-only input; answer_key and auxiliary fields are ignored.

    Labels are present for EVERY choice. This prompt does not reveal which
    label is correct, supply gold science facts, or include demonstrations.
    """
    question = _text(row.get("question"), "question")
    choices = row.get("choices")
    if not isinstance(choices, list) or len(choices) != 4:
        raise ValueError("Prompt requires four canonical choices")
    lines = []
    for label, choice in zip(LABELS, choices, strict=True):
        if not isinstance(choice, dict) or choice.get("label") != label:
            raise ValueError("Prompt choices must be ordered A, B, C, D")
        lines.append(f"{label}. {_text(choice.get('text'), 'choice text')}")
    return ("Answer the following multiple-choice science question. "
            "Choose the single best answer. Reply with only one capital letter: A, B, C, or D.\n\n"
            f"Question: {question}\n" + "\n".join(lines))


def _base_manifest():
    return {"schema_version": 1, "dataset": "OpenBookQA", "config": "main", "revision": RELEASE,
            "source_url": SOURCE_URL, "source_documentation": SOURCE_DOCUMENTATION,
            "archive_sha256": ARCHIVE_SHA256,
            "normalization": "UTF-8 LF JSONL; canonical A/B/C/D order; exact question/choice text; no Additional facts",
            "splits": {}}


def _validate_manifest(manifest):
    expected = _base_manifest()
    for key in ("schema_version", "dataset", "config", "revision", "source_url", "archive_sha256"):
        if manifest.get(key) != expected[key]:
            raise ValueError(f"Dataset manifest has unexpected {key}")
    if not isinstance(manifest.get("splits"), dict):
        raise ValueError("Dataset manifest requires a splits object")


def load_dataset(directory, split="test"):
    """Read only local, hash-verified files. Returns (canonical rows, metadata).

    metadata.sha256 identifies the normalized JSONL; raw_sha256 identifies the
    exact original Main member. Raw bytes are re-normalized and compared, so a
    modified answer cannot be legitimized by editing only the manifest.
    """
    if split not in SPLITS:
        raise ValueError(f"Unsupported split {split!r}; use validation/test/train")
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    _validate_manifest(manifest)
    entry = manifest["splits"].get(split)
    if not isinstance(entry, dict):
        raise ValueError(f"Split {split!r} is not prepared; run python -m capacity_qwen.openbookqa_data")
    spec = SPLITS[split]
    raw = (directory / "raw" / f"{split}.jsonl").read_bytes()
    raw_digest = sha256(raw)
    if raw_digest != spec["raw_sha256"] or raw_digest != entry.get("raw_sha256"):
        raise ValueError(f"{split}: original data SHA256 mismatch")
    rows = normalize_jsonl(raw)
    if len(rows) != spec["count"] or entry.get("num_examples") != len(rows):
        raise ValueError(f"{split}: unexpected number of examples")
    normalized = (directory / f"{split}.jsonl").read_bytes()
    digest = sha256(normalized)
    if digest != entry.get("sha256") or normalized != encode_rows(rows):
        raise ValueError(f"{split}: normalized data SHA256/content mismatch")
    return rows, {"name": "OpenBookQA", "config": "main", "split": split, "revision": RELEASE,
                  "source_url": SOURCE_URL, "archive_sha256": ARCHIVE_SHA256,
                  "raw_sha256": raw_digest, "sha256": digest, "normalized_sha256": digest,
                  "hash_scope": "sha256 is the exact normalized UTF-8 JSONL bytes",
                  "full_split_size": len(rows), "num_examples": len(rows),
                  "external_knowledge": False, "gold_facts_in_prompt": False}


def _fetch_archive():
    request = Request(SOURCE_URL, headers={"User-Agent": "CapacityAware-Qwen3-OpenBookQA/1.0"})
    with urlopen(request, timeout=120) as response:
        # The pinned official file is approximately 1.4 MB. Bound memory even
        # if a remote error unexpectedly returns a different resource.
        data = response.read(8 * 1024 * 1024 + 1)
    if len(data) > 8 * 1024 * 1024:
        raise ValueError("Unexpectedly large OpenBookQA archive")
    return data


def prepare_dataset(output_dir=ROOT / "data" / "openbookqa", splits=("validation", "test"), archive_path=None, force=False):
    """Download and prepare selected official Main splits, with no model use."""
    splits = list(dict.fromkeys(splits))
    if not splits or any(split not in SPLITS for split in splits):
        raise ValueError("Select at least one of validation/test/train")
    output_dir = Path(output_dir)
    manifest_path = output_dir / "manifest.json"
    manifest = _base_manifest()
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        _validate_manifest(manifest)
        if not force and all(split in manifest["splits"] for split in splits):
            for split in splits:
                load_dataset(output_dir, split)
            return manifest
    archive = Path(archive_path).read_bytes() if archive_path else _fetch_archive()
    if sha256(archive) != ARCHIVE_SHA256:
        raise ValueError("Official OpenBookQA archive SHA256 mismatch; refusing unpinned data")
    prepared = {}
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        for split in splits:
            spec = SPLITS[split]
            # Read exact known members only. No archive extractall or arbitrary
            # member path is ever used as a filesystem destination.
            member = f"{RELEASE}/Data/Main/{spec['member']}"
            raw = zipped.read(member)
            if sha256(raw) != spec["raw_sha256"]:
                raise ValueError(f"{split}: official archive member SHA256 mismatch")
            rows = normalize_jsonl(raw)
            if len(rows) != spec["count"]:
                raise ValueError(f"{split}: expected {spec['count']} examples, got {len(rows)}")
            normalized = encode_rows(rows)
            prepared[split] = (raw, normalized)
            manifest["splits"][split] = {"num_examples": len(rows), "archive_member": member,
                                          "raw_sha256": spec["raw_sha256"], "sha256": sha256(normalized),
                                          "file": f"{split}.jsonl", "raw_file": f"raw/{split}.jsonl"}
    (output_dir / "raw").mkdir(parents=True, exist_ok=True)
    for split, (raw, normalized) in prepared.items():
        (output_dir / "raw" / f"{split}.jsonl").write_bytes(raw)
        (output_dir / f"{split}.jsonl").write_bytes(normalized)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for split in splits:
        load_dataset(output_dir, split)
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=ROOT / "data" / "openbookqa")
    p.add_argument("--splits", nargs="+", choices=tuple(SPLITS), default=["validation", "test"])
    p.add_argument("--archive", type=Path, help="Use an existing official zip, still verifying its pinned hash")
    p.add_argument("--force", action="store_true", help="Recreate selected splits from the verified archive")
    args = p.parse_args(argv)
    manifest = prepare_dataset(args.output_dir, args.splits, args.archive, args.force)
    for split in args.splits:
        entry = manifest["splits"][split]
        print(f"{split}: {entry['num_examples']} examples, SHA256={entry['sha256']}")
    print(f"Prepared offline dataset: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
