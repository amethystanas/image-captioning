import json
from pathlib import Path

import pytest
from PIL import Image

from clipcap.evaluation.figures import (
    load_history,
    plot_examples,
    plot_training_curves,
    rank_captions,
)

CAPTIONS = [
    {
        "image": "a.jpg",
        "caption": "a dog runs in the park",
        "references": ["a dog runs in the park"],
    },
    {"image": "b.jpg", "caption": "a cat", "references": ["a cat sleeps on a sofa"]},
    {"image": "c.jpg", "caption": "xyzzy", "references": ["two kids play football"]},
    {"image": "d.jpg", "caption": "", "references": ["a bird flies over the sea"]},
]


def _run(tmp_path: Path, name: str, val_losses: list[float]) -> Path:
    directory = tmp_path / name
    directory.mkdir()
    history = [
        {"epoch": epoch, "train_loss": 3.0 - 0.3 * epoch, "val_loss": loss, "learning_rate": 1e-4}
        for epoch, loss in enumerate(val_losses, start=1)
    ]
    (directory / "history.json").write_text(json.dumps(history), encoding="utf-8")
    return directory


@pytest.fixture
def report(tmp_path: Path) -> Path:
    images = tmp_path / "images"
    images.mkdir()
    for index, item in enumerate(CAPTIONS):
        Image.new("RGB", (40, 30), (60 * index, 100, 150)).save(images / item["image"])
    content = {
        "split": "test",
        "num_images": len(CAPTIONS),
        "scores": {"bleu4": 0.2},
        "generation": {"strategy": "greedy"},
        "captions": CAPTIONS,
    }
    path = tmp_path / "eval.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def _is_png(path: Path) -> bool:
    return path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and path.stat().st_size > 2000


def test_training_curves_are_written_for_several_runs(tmp_path: Path) -> None:
    runs = [_run(tmp_path, "mlp", [2.7, 2.6, 2.65]), _run(tmp_path, "transformer", [2.8, 2.5])]
    output = plot_training_curves(runs, tmp_path / "figures" / "curves.png")
    assert output == tmp_path / "figures" / "curves.png"
    assert _is_png(output)


def test_history_errors_are_explicit(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="training history not found"):
        load_history(tmp_path / "absent")
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "history.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="contains no epoch"):
        load_history(empty)
    with pytest.raises(ValueError, match="no run directory given"):
        plot_training_curves([], tmp_path / "curves.png")


def test_captions_are_ranked_from_best_to_worst(report: Path) -> None:
    ranking = rank_captions(json.loads(report.read_text(encoding="utf-8")))
    assert [image for image, _ in ranking] == ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
    assert ranking[0][1] > ranking[1][1] > ranking[2][1] == ranking[3][1] == 0.0


@pytest.mark.parametrize(("kind", "count"), [("best", 2), ("worst", 4), ("best", 10)])
def test_example_grids_are_written(report: Path, tmp_path: Path, kind: str, count: int) -> None:
    output = plot_examples(
        report, tmp_path / "images", tmp_path / f"{kind}.png", kind=kind, count=count
    )
    assert _is_png(output)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({"kind": "median"}, "kind must be"), ({"count": 0}, "count must be positive")],
)
def test_invalid_example_requests_are_rejected(
    report: Path, tmp_path: Path, kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        plot_examples(report, tmp_path / "images", tmp_path / "x.png", **kwargs)  # type: ignore[arg-type]
