from __future__ import annotations

import json

from prepare_pubmedqa import prepare_dataset


def test_prepare_dataset_excludes_official_test_ids_and_filters_mesh(tmp_path):
    records = {
        "train-cardio": {
            "QUESTION": "Does the cardiac treatment help?",
            "CONTEXTS": ["A cardiac study abstract."],
            "MESHES": ["Cardiology", "Heart Failure"],
            "LONG_ANSWER": "The study found a benefit.\u2028Further details.",
            "final_decision": "yes",
        },
        "train-other": {
            "QUESTION": "Does the treatment work?",
            "CONTEXTS": ["A non-cardiac study."],
            "MESHES": ["Dermatology"],
            "LONG_ANSWER": "The study found a benefit.",
            "final_decision": "yes",
        },
        "heldout-cardio": {
            "QUESTION": "Held out cardiac question?",
            "CONTEXTS": ["Held out context."],
            "MESHES": ["Cardiology"],
            "LONG_ANSWER": "Held out conclusion.",
            "final_decision": "no",
        },
    }
    (tmp_path / "ori_pqal.json").write_text(json.dumps(records), encoding="utf-8")
    (tmp_path / "test_ground_truth.json").write_text(
        json.dumps({"heldout-cardio": "no"}),
        encoding="utf-8",
    )
    output = tmp_path / "train.jsonl"

    manifest = prepare_dataset(tmp_path, output)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert manifest["official_train_rows"] == 2
    assert manifest["cardiology_mesh_filtered_rows"] == 1
    assert len(rows) == 1
    assert rows[0]["id"] == "train-cardio"
    assert "Excerpt [1]" in rows[0]["context"]
    assert rows[0]["output"].endswith("Further details. [1]")
