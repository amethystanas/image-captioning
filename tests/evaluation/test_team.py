import json
from datetime import datetime
from pathlib import Path

import pytest

from clipcap.config import ExperimentConfig
from clipcap.evaluation.team import (
    count_parameters,
    export_predictions,
    git_commit,
    write_run_record,
)
from tests.helpers import make_tiny_model


def _report(tmp_path: Path, captions: list[dict[str, object]]) -> Path:
    content = {
        "split": "test",
        "num_images": len(captions),
        "scores": {"bleu4": 0.2},
        "generation": {"strategy": "beam", "beam_size": 5},
        "captions": captions,
    }
    path = tmp_path / "eval.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def test_predictions_use_the_shared_format(tmp_path: Path) -> None:
    report = _report(
        tmp_path,
        [
            {"image": "1.jpg", "caption": "A dog runs", "references": ["a dog"]},
            {"image": "2.jpg", "caption": "", "references": ["a cat"]},
        ],
    )
    output = export_predictions(report, tmp_path / "results" / "predictions" / "clipcap.json")
    assert json.loads(output.read_text(encoding="utf-8")) == {"1.jpg": "A dog runs", "2.jpg": ""}


def test_empty_report_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="contains no caption"):
        export_predictions(_report(tmp_path, []), tmp_path / "preds.json")


@pytest.mark.parametrize("freeze_gpt2", [True, False])
def test_parameter_counts(freeze_gpt2: bool) -> None:
    model = make_tiny_model(freeze_gpt2=freeze_gpt2)
    total, trainable = count_parameters(model)
    mapper = sum(parameter.numel() for parameter in model.mapper.parameters())
    assert total == sum(parameter.numel() for parameter in model.parameters())
    assert trainable == (mapper if freeze_gpt2 else total)
    assert 0 < mapper < total


def test_run_record_follows_the_shared_run_log_schema(tmp_path: Path) -> None:
    metrics = {"BLEU-4": 0.2265, "CIDEr": 0.6268, "CLIPScore": 0.75, "n_images": 1000}
    path = write_run_record(
        "C_clip_gpt2_mlp_frozen",
        ExperimentConfig(),
        metrics,
        tmp_path / "results" / "runs",
        model=make_tiny_model(),
        time_min=2.5,
        gpu_peak_mb=1364,
        now=datetime(2026, 11, 27, 18, 30, 5),
    )
    assert path.name == "C_clip_gpt2_mlp_frozen_20261127_183005.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert set(record) == {
        "name",
        "date",
        "status",
        "time_min",
        "gpu_peak_mb",
        "git_commit",
        "config",
        "metrics",
        "params_total",
        "params_trainable",
    }
    assert record["name"] == "C_clip_gpt2_mlp_frozen"
    assert record["date"] == "2026-11-27T18:30:05"
    assert record["status"] == "ok"
    assert record["metrics"] == metrics
    assert record["config"]["model"]["mapper_type"] == "mlp"
    assert record["params_trainable"] < record["params_total"]
    assert (record["time_min"], record["gpu_peak_mb"]) == (2.5, 1364)


def test_run_record_keeps_the_loss_history(tmp_path: Path) -> None:
    history = [{"epoch": 1, "train_loss": 3.2, "val_loss": 2.6}]
    path = write_run_record("run", ExperimentConfig(), {}, tmp_path, history=history)
    assert json.loads(path.read_text(encoding="utf-8"))["history"] == history


def test_run_record_leaves_unknown_measurements_empty(tmp_path: Path) -> None:
    path = write_run_record("run", ExperimentConfig(), {"CIDEr": 0.5}, tmp_path)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["time_min"] is None
    assert record["gpu_peak_mb"] is None
    assert "params_total" not in record
    assert "history" not in record


@pytest.mark.parametrize("name", ["", "a/b"])
def test_invalid_run_names_are_rejected(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match="invalid run name"):
        write_run_record(name, ExperimentConfig(), {}, tmp_path)


def test_git_commit_inside_and_outside_a_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commit = git_commit()
    assert commit is None or len(commit) >= 7
    monkeypatch.chdir(tmp_path)
    assert git_commit() is None
