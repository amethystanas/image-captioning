"""Caption metrics, evaluation reports, comparison table, team export and figures."""

import json
import math
import os
import re
import subprocess
import textwrap
from datetime import datetime
from pathlib import Path

import torch
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.rouge.rouge import Rouge
from tqdm import tqdm

from clipcap.data import open_image
from clipcap.generation import generate

COLUMNS = {f"bleu{n}": f"BLEU-{n}" for n in (1, 2, 3, 4)}
COLUMNS |= {"meteor": "METEOR", "rouge_l": "ROUGE-L", "cider": "CIDEr"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def report_path(cfg, split):
    return Path(cfg["training"]["output_dir"], f"eval_{split}_{cfg['generation']['strategy']}.json")


def tokenize_for_scoring(text):
    """Pure-Python stand-in for the Java PTB tokenizer of the official pipeline."""
    text = re.sub(r"[^\w\s']|_", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def _prepare(references, hypotheses):
    images = sorted(hypotheses)
    truth = {image: [tokenize_for_scoring(ref) for ref in references[image]] for image in images}
    return truth, {image: [tokenize_for_scoring(hypotheses[image])] for image in images}


def compute_metrics(references, hypotheses, meteor=False):
    truth, results = _prepare(references, hypotheses)
    bleu, _ = Bleu(4).compute_score(truth, results, verbose=0)
    scores = {f"bleu{n}": float(value) for n, value in enumerate(bleu, start=1)}
    scores["rouge_l"] = float(Rouge().compute_score(truth, results)[0])
    scores["cider"] = float(Cider().compute_score(truth, results)[0])
    if meteor:
        # METEOR's Java process crashes under locales with a decimal comma.
        os.environ.update(LC_ALL="C", LANG="C")
        scorer = Meteor()
        try:
            scores["meteor"] = float(scorer.compute_score(truth, results)[0])
        finally:
            if scorer.lock.locked():  # left held by a failure, it would block the destructor
                scorer.lock.release()
            scorer.meteor_p.kill()
            scorer.meteor_p.wait()
    return scores


def per_image_cider(references, hypotheses):
    truth, results = _prepare(references, hypotheses)
    return dict(zip(truth, map(float, Cider().compute_score(truth, results)[1]), strict=True))


def evaluate(model, tokenizer, names, embeddings, references, split_names, cfg, split, meteor):
    rows = {name: row for row, name in enumerate(names)}
    generator = torch.Generator().manual_seed(cfg["training"]["seed"])
    captions, batch_size = {}, cfg["training"]["batch_size"]
    for start in tqdm(range(0, len(split_names), batch_size), desc="captioning"):
        batch = split_names[start : start + batch_size]
        inputs = embeddings[[rows[name] for name in batch]].to(next(model.parameters()).device)
        ids = generate(model, inputs, cfg["generation"], tokenizer.eos_token_id, generator)
        captions.update((n, tokenizer.decode(i).strip()) for n, i in zip(batch, ids, strict=True))
    items = [{"image": n, "caption": c, "references": references[n]} for n, c in captions.items()]
    return {
        "split": split,
        "num_images": len(captions),
        "scores": compute_metrics(references, captions, meteor),
        "generation": cfg["generation"],
        "captions": items,
    }


def results_table(paths):
    reports = [read_json(path) for path in paths]
    keys = [key for key in COLUMNS if any(key in report["scores"] for report in reports)]
    best = {key: max(report["scores"].get(key, 0) for report in reports) for key in keys}
    rows = [["Run", "Split", "Decoding", *(COLUMNS[key] for key in keys)]]
    rows.append(["---"] * 3 + ["---:"] * len(keys))
    for path, report in zip(paths, reports, strict=True):
        cfg = report["generation"]
        details = {"beam": f" ({cfg['beam_size']})", "nucleus": f" (p={cfg['top_p']})"}
        decoding = cfg["strategy"] + details.get(cfg["strategy"], "")
        rows.append([Path(path).parent.name, report["split"], decoding])
        for key in keys:
            value = report["scores"].get(key)
            text = "n/a" if value is None else f"{100 * value:.2f}"
            rows[-1].append(f"**{text}**" if value == best[key] and len(reports) > 1 else text)
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def export_team(report, name, split, predictions_dir, runs_dir=None, model=None, **details):
    """Write the predictions for evaluate.py and, given the model, the record for runlog.py."""
    predictions = {item["image"]: item["caption"] for item in read_json(report)["captions"]}
    written = [write_json(Path(predictions_dir) / f"preds_{name}_{split}.json", predictions)]
    if model is not None:
        now = datetime.now()
        commit = subprocess.getoutput("git rev-parse --short HEAD 2>/dev/null") or None
        record = {"name": name, "date": now.isoformat(timespec="seconds"), "status": "ok"}
        record |= {"git_commit": commit, **details}
        record["params_total"] = sum(p.numel() for p in model.parameters())
        record["params_trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        written.append(write_json(Path(runs_dir) / f"{name}_{now:%Y%m%d_%H%M%S}.json", record))
    return written


def plot_training_curves(run_dirs, output):
    from matplotlib.figure import Figure

    axis = (figure := Figure(figsize=(7.0, 4.2))).subplots()
    for position, run in enumerate(run_dirs):
        history, colour = read_json(Path(run) / "history.json"), f"C{position}"
        epochs = [item["epoch"] for item in history]
        val_loss = [item["val_loss"] for item in history]
        axis.plot(epochs, [item["train_loss"] for item in history], "--", color=colour, alpha=0.7)
        axis.plot(epochs, val_loss, "-", color=colour, label=Path(run).name)
        axis.plot(epochs[val_loss.index(min(val_loss))], min(val_loss), "o", color=colour)
    axis.set(xlabel="Epoch", ylabel="Loss per token (nats)")
    axis.set_title("Validation (solid) and training (dashed) loss; dot = best epoch")
    axis.xaxis.get_major_locator().set_params(integer=True)
    axis.grid(alpha=0.3)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output, dpi=150)


def plot_examples(report_path, images_dir, output, kind, count):
    from matplotlib.figure import Figure

    report = read_json(report_path)
    captions = {item["image"]: item["caption"] for item in report["captions"]}
    references = {item["image"]: item["references"] for item in report["captions"]}
    scores = per_image_cider(references, captions)
    ranking = sorted(scores, key=lambda image: (-scores[image], image))
    chosen = ranking[:count] if kind == "best" else ranking[::-1][:count]
    rows, columns = math.ceil(len(chosen) / 3), min(3, len(chosen))
    figure = Figure(figsize=(4.2 * columns, 4.6 * rows))
    for position, image in enumerate(chosen, start=1):
        axis = figure.add_subplot(rows, columns, position)
        axis.axis("off")
        axis.imshow(open_image(Path(images_dir) / image))
        generated = textwrap.fill(f"Generated: {captions[image] or '(empty)'}", 44)
        reference = textwrap.fill(f"Reference: {references[image][0]}", 44)
        title = f"{generated}\n{reference}\nCIDEr {scores[image]:.2f}"
        axis.set_title(title, fontsize=9, loc="left")
    figure.suptitle(f"{kind.capitalize()} captions by CIDEr ({report['split']} split)")
    figure.tight_layout()
    figure.savefig(output, dpi=150)
