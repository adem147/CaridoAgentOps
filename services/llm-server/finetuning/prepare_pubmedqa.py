"""Prepare a cardiology-relevant PubMedQA research baseline without test leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path


PUBMEDQA_COMMIT = "1cbae8e92f72f20c8d3747cbb3bf5bc53554d997"
DATASET_DIR = Path(__file__).resolve().parent / "data" / "pubmedqa"
SOURCES = {
    "ori_pqal.json": (
        f"https://raw.githubusercontent.com/pubmedqa/pubmedqa/{PUBMEDQA_COMMIT}/data/ori_pqal.json",
        "8b3276be8942ebbd77f3ddcda12c1749bf0e490045a736fd8438ee40cf37a41d",
    ),
    "test_ground_truth.json": (
        f"https://raw.githubusercontent.com/pubmedqa/pubmedqa/{PUBMEDQA_COMMIT}/data/test_ground_truth.json",
        "939fe566f09017d13b1ca64d2ddfee0bc2374b366048152997669cccedc44d51",
    ),
}

_CARDIOLOGY_MESH = re.compile(
    r"cardio|heart|coronary|myocard|atrial|ventricular|valv|aortic|"
    r"hypertension|blood pressure|arrhythm|ischemi|infarct|angina|"
    r"fibrillation|tachycardia|bradycardia|vascular|stroke|lipid|"
    r"cholesterol|statin",
    re.IGNORECASE,
)


def download_sources(destination: Path = DATASET_DIR) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for filename, (url, expected_hash) in SOURCES.items():
        target = destination / filename
        if target.is_file():
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            if digest == expected_hash:
                continue
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected_hash:
            raise ValueError(f"SHA-256 mismatch for {filename}: {digest}")
        target.write_bytes(data)


def _format_row(pmid: str, record: dict) -> dict:
    contexts = record.get("CONTEXTS") or []
    long_answer = str(record.get("LONG_ANSWER", "")).strip()
    decision = str(record.get("final_decision", "")).strip().lower()
    question = str(record.get("QUESTION", "")).strip()
    if not contexts or not question or not long_answer or decision not in {"yes", "no", "maybe"}:
        raise ValueError(f"Invalid PubMedQA example: PMID {pmid}")

    evidence = "\n".join(str(context).strip() for context in contexts if str(context).strip())
    return {
        "id": str(pmid),
        "dataset": "PubMedQA",
        "instruction": question,
        "context": f"PubMed abstract, PMID {pmid}.\nExcerpt [1]:\n{evidence}",
        "output": f"Conclusion: {decision}. {long_answer} [1]",
    }


def prepare_dataset(
    source_dir: Path = DATASET_DIR,
    output_file: Path | None = None,
) -> dict:
    output_file = output_file or source_dir / "pubmedqa_cardiology_train.jsonl"
    records = json.loads((source_dir / "ori_pqal.json").read_text(encoding="utf-8"))
    heldout_ids = set(
        json.loads((source_dir / "test_ground_truth.json").read_text(encoding="utf-8"))
    )
    train_records = {
        str(pmid): record
        for pmid, record in records.items()
        if str(pmid) not in heldout_ids
    }

    selected = []
    for pmid, record in train_records.items():
        mesh_terms = " ".join(str(term) for term in record.get("MESHES", []))
        if _CARDIOLOGY_MESH.search(mesh_terms):
            selected.append(_format_row(pmid, record))

    if not selected:
        raise ValueError(
            "No cardiology-related training rows found in the official train split."
        )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")

    metadata = {
        "dataset": "PubMedQA labeled (PQA-L)",
        "source_commit": PUBMEDQA_COMMIT,
        "license_declared_by_dataset_card": "MIT",
        "source_rows": len(records),
        "official_heldout_ids_excluded": len(heldout_ids),
        "official_train_rows": len(train_records),
        "cardiology_mesh_filtered_rows": len(selected),
        "output_file": str(output_file),
        "use_limit": (
            "Research QA pipeline baseline only; not ESC guideline training or "
            "clinical decision support."
        ),
    }
    metadata_file = output_file.with_name("pubmedqa_manifest.json")
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if not args.skip_download:
        download_sources(args.data_dir)
    print(json.dumps(prepare_dataset(args.data_dir, args.output), indent=2))


if __name__ == "__main__":
    main()
