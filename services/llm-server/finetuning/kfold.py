"""Deterministic K-fold splitting for local instruction-training JSONL files."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path


_WHITESPACE = re.compile(r"\s+")


def canonical_row(row: dict) -> str:
    if "messages" in row:
        messages = [
            f"{str(message.get('role', ''))}:{str(message.get('content', '')).strip()}"
            for message in row["messages"]
        ]
        return _WHITESPACE.sub(" ", "\n".join(messages)).strip().lower()

    parts = [
        str(row.get("instruction", "")).strip(),
        str(row.get("context", "")).strip(),
        str(row.get("output", "")).strip(),
    ]
    return _WHITESPACE.sub(" ", "\n".join(parts)).strip().lower()


def row_group(row: dict) -> str:
    for key in ("patient_id", "subject_id", "pubmed_id", "id", "source", "domain"):
        value = row.get(key)
        if value not in (None, ""):
            return f"{key}:{value}"
    return "row:" + hashlib.sha256(canonical_row(row).encode("utf-8")).hexdigest()


def validate_rows(rows: list[dict]) -> None:
    if not rows:
        raise ValueError("training file contains no rows")

    seen: dict[str, int] = {}
    for index, row in enumerate(rows):
        if "messages" not in row and not {"instruction", "output"} <= row.keys():
            raise ValueError(
                f"row {index} must contain either 'messages' or "
                "'instruction' and 'output'"
            )
        canonical = canonical_row(row)
        if not canonical:
            raise ValueError(f"row {index} is empty")
        if canonical in seen:
            raise ValueError(
                f"duplicate or overlapping training row at indexes "
                f"{seen[canonical]} and {index}"
            )
        seen[canonical] = index


def split_rows(rows: list[dict], k: int, seed: int = 42) -> list[list[int]]:
    if k < 2:
        raise ValueError("K-fold requires k >= 2")
    validate_rows(rows)
    if len(rows) < k:
        raise ValueError(
            f"K-fold k={k} requires at least {k} unique rows; found {len(rows)}"
        )

    group_indexes: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        group_indexes[row_group(row)].append(index)

    if len(group_indexes) < k:
        raise ValueError(
            f"K-fold k={k} requires at least {k} independent groups; "
            f"found {len(group_indexes)}"
        )

    rng = random.Random(seed)
    groups = list(group_indexes)
    rng.shuffle(groups)
    folds: list[list[int]] = [[] for _ in range(k)]
    for fold_index, group in enumerate(groups):
        folds[fold_index % k].extend(group_indexes[group])
    for fold in folds:
        fold.sort()

    if any(not fold for fold in folds):
        raise ValueError("one or more folds is empty")
    return folds


def write_fold_files(
    rows: list[dict],
    folds: list[list[int]],
    output_dir: Path,
) -> list[tuple[Path, Path]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_files: list[tuple[Path, Path]] = []

    for fold_index, validation_indexes in enumerate(folds):
        validation_set = set(validation_indexes)
        train_indexes = [
            index
            for index in range(len(rows))
            if index not in validation_set
        ]
        fold_dir = output_dir / f"fold_{fold_index + 1}"
        fold_dir.mkdir(parents=True)
        train_path = fold_dir / "train.jsonl"
        validation_path = fold_dir / "validation.jsonl"

        for path, indexes in ((train_path, train_indexes), (validation_path, validation_indexes)):
            with path.open("w", encoding="utf-8") as handle:
                for index in indexes:
                    handle.write(json.dumps(rows[index], ensure_ascii=False) + "\n")
        fold_files.append((train_path, validation_path))

    return fold_files
