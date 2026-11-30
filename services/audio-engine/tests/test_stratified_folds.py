from pathlib import Path
import sys

import pytest

AUDIO_SERVICE = Path(__file__).resolve().parents[1]
if str(AUDIO_SERVICE) not in sys.path:
    sys.path.insert(0, str(AUDIO_SERVICE))

from create_stratified_folds import create_folds, patient_id


def test_patient_id_uses_filename_prefix():
    assert patient_id(Path("patient42_normal.wav")) == "patient42"


def test_create_folds_keeps_patients_separate(tmp_path: Path):
    source = tmp_path / "source"
    for class_name in ("normal", "abnormal"):
        (source / class_name).mkdir(parents=True)

    for patient in range(12):
        for class_name in ("normal", "abnormal"):
            (source / class_name / f"patient{patient}_{class_name}.wav").write_bytes(b"wav")

    output = tmp_path / "folds"
    create_folds(source, output, n_splits=5, seed=42)

    patient_folds = {}
    for fold_dir in sorted(output.glob("fold_*")):
        patients = {
            patient_id(path)
            for path in fold_dir.rglob("*.wav")
        }
        for patient in patients:
            assert patient not in patient_folds
            patient_folds[patient] = fold_dir.name
    assert len(patient_folds) == 12


def test_create_folds_requires_two_splits(tmp_path: Path):
    source = tmp_path / "source"
    with pytest.raises(ValueError, match="at least 2"):
        create_folds(source, tmp_path / "folds", n_splits=1, seed=42)
