# Modèle C : CLIP + GPT-2 (préfixe, type ClipCap)

Code dans `src/clipcap/`, configurations dans `configs/`. Les trois runs sont
déjà entraînés : il n'y a pas besoin de les réentraîner.

## Résultats déjà disponibles (rien à lancer)

- Tableau commun : `cd f8k && python ../runlog.py` (runs `C_mlp_frozen`,
  `C_transformer_frozen`, `C_mlp_finetune`). Chaque fichier de
  `f8k/results/runs/C_*.json` contient aussi les loss par époque (`history`).
- Légendes du test au format de `evaluate.py` : `f8k/results/clipcap/preds/`.
- Par run, dans `f8k/results/clipcap/<run>/` : `history.json` (loss
  d'entraînement et de validation, perplexité, learning rate par époque) et
  `eval_{val,test}_beam.json` (métriques et légende de chaque image).

## Utiliser les modèles entraînés

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
scripts/download_checkpoints.sh            # outputs/<run>/best.pt (125 Mo, 167 Mo, 624 Mo)
```

Ensuite, avec `<run>` parmi `mlp_frozen`, `transformer_frozen`, `mlp_finetune` :

```bash
# Données Flickr8k et features CLIP (une fois)
.venv/bin/clipcap download --config configs/<run>.yaml
.venv/bin/clipcap extract --config configs/<run>.yaml

# Métriques sur le test (--meteor demande Java)
.venv/bin/clipcap evaluate --config configs/<run>.yaml --split test

# Légender des images
.venv/bin/clipcap caption --config configs/<run>.yaml image1.jpg image2.jpg

# Tableau comparatif des rapports d'évaluation
.venv/bin/clipcap report outputs/*/eval_test_beam.json
```
