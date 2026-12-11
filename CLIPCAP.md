# CLIP + GPT-2 (ClipCap)

Le code est dans `src/clipcap/` et les réglages des expériences dans `configs/`.
Les trois modèles (`mlp_frozen`, `transformer_frozen`, `mlp_finetune`) sont déjà entraînés.

## Résultats

- Scores : `f8k/results/runs/C_*.json` (tableau avec `cd f8k && python -m shared.runlog`)
- Phrases générées sur le test : `f8k/results/clipcap/preds/`
- Courbes d'entraînement et scores de chaque image : `f8k/results/clipcap/<modèle>/`

## Utiliser les modèles entraînés

Installer et télécharger les modèles :
```bash
python3 -m venv .venv
.venv/bin/pip install -e .
scripts/download_checkpoints.sh
```

Préparer les données (une fois), avec `<modèle>` = `mlp_frozen`, `transformer_frozen` ou `mlp_finetune` :
```bash
.venv/bin/clipcap download --config configs/<modèle>.yaml
.venv/bin/clipcap extract --config configs/<modèle>.yaml
```

Calculer les scores sur le test (nos résultats utilisent une beam search de taille 5) :
```bash
.venv/bin/clipcap evaluate --config configs/<modèle>.yaml --split test --beam-search 5
```

Décrire ses propres images :
```bash
.venv/bin/clipcap caption --config configs/<modèle>.yaml --beam-search 5 image1.jpg image2.jpg
```

Réentraîner un modèle :
```bash
.venv/bin/clipcap train --config configs/<modèle>.yaml
```

Ou tout d'un coup (données, entraînement, évaluation) : `scripts/run_experiment.sh configs/<modèle>.yaml`
