# Journal des runs : chaque run écrit un fichier JSON dans results/runs/.
# Utilisation dans un script d'entraînement :
#     with RunLogger("D_attn", model=model, lr=4e-4) as run:
#         ...
#         run.add(**scores)
# Afficher le tableau de tous les runs (depuis f8k/) : python -m shared.runlog
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

RUNS_DIR = Path("results/runs")


def count_params(model):
    total = 0
    trainable = 0
    for p in model.parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    return total, trainable


def git_commit():
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return None


class RunLogger:
    def __init__(self, name, model=None, runs_dir=RUNS_DIR, **config):
        self.name = name
        self.model = model
        self.runs_dir = Path(runs_dir)
        self.config = config
        self.metrics = {}

    def add(self, **metrics):
        self.metrics.update(metrics)

    def __enter__(self):
        self.t0 = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            status = "ok"
        else:
            status = "erreur: " + exc_type.__name__
        gpu_mb = None
        if torch.cuda.is_available():
            gpu_mb = round(torch.cuda.max_memory_allocated() / 2**20)

        rec = {
            "name": self.name,
            "date": datetime.now().isoformat(timespec="seconds"),
            "status": status,
            "time_min": round((time.time() - self.t0) / 60, 2),
            "gpu_peak_mb": gpu_mb,
            "git_commit": git_commit(),
            "config": self.config,
            "metrics": self.metrics,
        }
        if self.model is not None:
            rec["params_total"], rec["params_trainable"] = count_params(self.model)

        self.runs_dir.mkdir(parents=True, exist_ok=True)
        path = self.runs_dir / f"{self.name}_{datetime.now():%Y%m%d_%H%M%S}.json"
        path.write_text(json.dumps(rec, indent=2, ensure_ascii=False))
        print("[runlog] run enregistré :", path)
        return False  # on laisse passer les erreurs


def show(runs_dir=RUNS_DIR):
    files = sorted(Path(runs_dir).glob("*.json"))
    if not files:
        print(f"Aucun run dans {runs_dir}")
        return
    cols = ["name", "status", "params_trainable", "time_min", "gpu_peak_mb", "BLEU-4", "CIDEr", "CLIPScore"]

    rows = []
    for f in files:
        r = json.loads(f.read_text())
        values = dict(r)
        values.update(r.get("metrics", {}))
        row = []
        for c in cols:
            if values.get(c) is None:
                row.append("-")
            else:
                row.append(str(values[c]))
        rows.append(row)

    # largeur de chaque colonne = le texte le plus long
    widths = []
    for k, c in enumerate(cols):
        w = len(c)
        for row in rows:
            w = max(w, len(row[k]))
        widths.append(w)

    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for row in rows:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        show(sys.argv[1])
    else:
        show()
