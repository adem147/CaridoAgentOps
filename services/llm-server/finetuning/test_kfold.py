from __future__ import annotations

from kfold import split_rows, validate_rows, write_fold_files


def instruction_row(question: str, subject: str = "hf") -> dict:
    return {
        "instruction": question,
        "context": "ESC guideline excerpt.",
        "output": "The guideline gives a recommendation.",
        "subject_id": subject,
    }


def test_split_rows_is_deterministic_and_disjoint():
    rows = [instruction_row(f"question {index}", subject=f"subject-{index}") for index in range(12)]
    first = split_rows(rows, 5, seed=42)
    second = split_rows(rows, 5, seed=42)

    assert first == second
    assert sorted(index for fold in first for index in fold) == list(range(12))
    for fold in first:
        assert fold
    assert all(
        set(rows[index]["subject_id"] for index in fold_a).isdisjoint(
            set(rows[index]["subject_id"] for index in fold_b)
        )
        for i, fold_a in enumerate(first)
        for j, fold_b in enumerate(first)
        if i < j
    )


def test_validation_rejects_duplicates():
    rows = [instruction_row("same question"), instruction_row("same question")]
    try:
        validate_rows(rows)
    except ValueError as error:
        assert "duplicate" in str(error)
    else:
        raise AssertionError("duplicate rows should be rejected")


def test_write_fold_files_has_no_overlap(tmp_path):
    rows = [instruction_row(f"question {index}", subject=f"subject-{index}") for index in range(10)]
    folds = split_rows(rows, 5, seed=42)
    files = write_fold_files(rows, folds, tmp_path)

    assert len(files) == 5
    for train_path, validation_path in files:
        train_ids = {
            line["instruction"]
            for line in map(
                lambda text: __import__("json").loads(text),
                train_path.read_text(encoding="utf-8").splitlines(),
            )
        }
        validation_ids = {
            line["instruction"]
            for line in map(
                lambda text: __import__("json").loads(text),
                validation_path.read_text(encoding="utf-8").splitlines(),
            )
        }
        assert train_ids.isdisjoint(validation_ids)
