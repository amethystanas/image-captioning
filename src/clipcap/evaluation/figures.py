"""Figures for the report: training curves and best / worst captions.

Requires matplotlib (``pip install clipcap[viz]``).
"""

from __future__ import annotations

import json
import textwrap
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from clipcap.evaluation.metrics import per_image_cider
from clipcap.evaluation.report import load_report
from clipcap.training.tracking import HISTORY_FILE


def _pyplot() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("figures need matplotlib: pip install 'clipcap[viz]'") from exc
    return plt


def load_history(run_directory: str | Path) -> list[dict[str, float]]:
    """Read the loss history of a training run."""
    path = Path(run_directory) / HISTORY_FILE
    if not path.is_file():
        raise FileNotFoundError(f"training history not found: {path}")
    history: list[dict[str, float]] = json.loads(path.read_text(encoding="utf-8"))
    if not history:
        raise ValueError(f"{path} contains no epoch")
    return history


def plot_training_curves(run_directories: Sequence[str | Path], output: str | Path) -> Path:
    """Plot training and validation loss per epoch, one colour per run.

    Training loss is dashed, validation loss solid, and the best validation
    epoch of each run is marked.
    """
    if not run_directories:
        raise ValueError("no run directory given")
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(7.0, 4.2))
    for position, directory in enumerate(run_directories):
        history = load_history(directory)
        epochs = [item["epoch"] for item in history]
        colour = f"C{position}"
        name = Path(directory).name
        axis.plot(epochs, [item["train_loss"] for item in history], "--", color=colour, alpha=0.7)
        axis.plot(epochs, [item["val_loss"] for item in history], "-", color=colour, label=name)
        best = min(history, key=lambda item: item["val_loss"])
        axis.plot(best["epoch"], best["val_loss"], "o", color=colour)
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss per token (nats)")
    axis.set_title("Validation (solid) and training (dashed) loss; dot = best epoch")
    axis.xaxis.get_major_locator().set_params(integer=True)
    axis.grid(alpha=0.3)
    axis.legend(frameon=False)
    return _save(figure, output)


def rank_captions(report: Mapping[str, Any]) -> list[tuple[str, float]]:
    """Return ``(image, CIDEr)`` pairs of an evaluation report, best first."""
    references = {item["image"]: item["references"] for item in report["captions"]}
    hypotheses = {item["image"]: item["caption"] for item in report["captions"]}
    scores = per_image_cider(references, hypotheses)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def plot_examples(
    report_path: str | Path,
    images_dir: str | Path,
    output: str | Path,
    *,
    kind: str = "best",
    count: int = 6,
) -> Path:
    """Show the ``count`` best or worst captioned images of an evaluation report.

    Each image comes with the generated caption, its CIDEr score and the
    first reference caption.
    """
    if kind not in ("best", "worst"):
        raise ValueError("kind must be 'best' or 'worst'")
    if count <= 0:
        raise ValueError("count must be positive")
    from PIL import Image

    report = load_report(report_path)
    ranking = rank_captions(report)
    chosen = ranking[:count] if kind == "best" else ranking[::-1][:count]
    by_image = {item["image"]: item for item in report["captions"]}

    plt = _pyplot()
    columns = min(3, len(chosen))
    rows = -(-len(chosen) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 4.6 * rows), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for axis, (image, score) in zip(axes.flat, chosen, strict=False):
        with Image.open(Path(images_dir) / image) as picture:
            axis.imshow(picture.convert("RGB"))
        item = by_image[image]
        generated = textwrap.fill(f"Generated: {item['caption'] or '(empty)'}", 44)
        reference = textwrap.fill(f"Reference: {item['references'][0]}", 44)
        axis.set_title(f"{generated}\n{reference}\nCIDEr {score:.2f}", fontsize=9, loc="left")
    figure.suptitle(f"{kind.capitalize()} captions by CIDEr ({report['split']} split)")
    return _save(figure, output)


def _save(figure: Any, output: str | Path) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    _pyplot().close(figure)
    return output
