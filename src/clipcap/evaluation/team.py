"""Bridge to the team's shared tooling at the repository root.

The three models of the project are compared with the same scripts:

* ``evaluate.py --preds <file>`` scores a ``{image id: caption}`` JSON file;
* ``runlog.py`` lists one JSON record per run found in ``results/runs/``,
  run from the dataset folder (``cd f8k && python ../runlog.py``).

This module writes both files from a clipcap run, so that its results enter
the common comparison without duplicating the shared scripts.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from torch import nn

from clipcap.config import ExperimentConfig
from clipcap.evaluation.report import load_report


def export_predictions(report_path: str | Path, output: str | Path) -> Path:
    """Write the captions of an evaluation report as ``{image id: caption}``.

    Image ids are file names, as in the shared ``captions.json``.
    """
    report = load_report(report_path)
    predictions = {item["image"]: item["caption"] for item in report["captions"]}
    if not predictions:
        raise ValueError(f"{report_path} contains no caption")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(predictions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return output


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return ``(total, trainable)`` parameter counts, as the shared run log does."""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def git_commit() -> str | None:
    """Return the short hash of the current commit, or ``None`` outside a repository."""
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return output.decode().strip()


def write_run_record(
    name: str,
    config: ExperimentConfig,
    metrics: Mapping[str, Any],
    runs_dir: str | Path,
    *,
    model: nn.Module | None = None,
    time_min: float | None = None,
    gpu_peak_mb: int | None = None,
    history: Sequence[Mapping[str, Any]] | None = None,
    now: datetime | None = None,
) -> Path:
    """Write a run record with the schema of the shared ``RunLogger``.

    ``metrics`` is typically the output of the shared ``evaluate.py``
    (``BLEU-4``, ``CIDEr``, ``CLIPScore``...). Training time and peak GPU
    memory are recorded only when known. ``history`` (the per-epoch losses of
    the run) is added under an extra ``history`` key, ignored by ``runlog.py``.
    """
    if not name or "/" in name:
        raise ValueError(f"invalid run name: {name!r}")
    now = now or datetime.now()
    record: dict[str, Any] = {
        "name": name,
        "date": now.isoformat(timespec="seconds"),
        "status": "ok",
        "time_min": time_min,
        "gpu_peak_mb": gpu_peak_mb,
        "git_commit": git_commit(),
        "config": config.to_dict(),
        "metrics": dict(metrics),
    }
    if model is not None:
        record["params_total"], record["params_trainable"] = count_parameters(model)
    if history is not None:
        record["history"] = [dict(epoch) for epoch in history]
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{name}_{now:%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
