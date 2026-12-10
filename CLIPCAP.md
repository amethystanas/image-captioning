# Modèle C : CLIP + GPT-2 (préfixe, type ClipCap)

Code dans `src/clipcap/` (7 fichiers), configurations dans `configs/`. Les trois runs sont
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
.venv/bin/clipcap evaluate --config configs/<run>.yaml --split test                    # normal : greedy, un mot à la fois
.venv/bin/clipcap evaluate --config configs/<run>.yaml --split test --beam-search 5    # beam search de largeur 5

# Légender des images (même option)
.venv/bin/clipcap caption --config configs/<run>.yaml image1.jpg image2.jpg
.venv/bin/clipcap caption --config configs/<run>.yaml --beam-search 5 image1.jpg image2.jpg
```

`--beam-search K` garde les K débuts de phrase les plus probables à chaque mot ;
`--beam-search 1` donne exactement le greedy. Les résultats publiés ont été
obtenus avec `--beam-search 5`. Les rapports sont écrits dans
`outputs/<run>/eval_<split>_greedy.json` ou `eval_<split>_beam.json`
(`--output` pour choisir un autre fichier).

```bash
# Tableau comparatif des rapports d'évaluation
.venv/bin/clipcap report outputs/*/eval_test_*.json

# Réentraîner (remplace outputs/<run>/best.pt), exporter au format de l'équipe, tracer les figures (matplotlib)
.venv/bin/clipcap train --config configs/<run>.yaml
.venv/bin/clipcap export --config configs/<run>.yaml --beam-search 5 --name C_<run>
.venv/bin/clipcap figures --output-dir outputs/figures --runs outputs/<run> --report outputs/<run>/eval_test_beam.json --images-dir data/flickr8k/Flicker8k_Dataset
```
