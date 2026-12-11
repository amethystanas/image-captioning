# Description d'images sur Flickr8k

Projet de vision par ordinateur, ENSEIRB-MATMECA (Bordeaux INP), 2026-2027.

Le modèle reçoit une photo et écrit une phrase qui la décrit. On compare trois modèles :
- un LSTM sans attention (Show and Tell) ;
- un LSTM avec attention (Show, Attend and Tell) ;
- CLIP + GPT-2 (ClipCap).

Le rapport et les slides sont dans `docs/`.

## Organisation

- `src/shared/` : le code commun à tous
  - `prepare_data.py` : découpe train / val / test et crée le vocabulaire
  - `extract_features.py` : passe chaque image une fois dans ResNet-50 et CLIP et sauvegarde le résultat
  - `evaluate.py` : calcule les scores (BLEU, METEOR, ROUGE-L, CIDEr, CLIPScore)
  - `clip_rerank.py` : parmi plusieurs phrases proposées, garde celle que CLIP trouve la plus proche de l'image
  - `runlog.py` : enregistre chaque entraînement et ses scores dans `results/runs/`
  - `common.py` : petites fonctions utilisées partout (vocabulaire, découpage en mots, seed)
- `src/lstm/` : les deux LSTM
  - `attention_lstm.py` : entraîne et teste le LSTM avec attention (`--no_attention` : sans attention)
  - `beam_candidates.py` : beam search sur un modèle entraîné
  - `attention_maps.py` : dessine où le modèle regarde pour chaque mot
  - `show_captions.py` : affiche des images avec les phrases des modèles
- `src/clipcap/` : CLIP + GPT-2, voir `CLIPCAP.md`
- `scripts/` : scripts qui lancent toutes les expériences (`run_D.sh` pour les LSTM)
- `f8k/results/` : nos résultats (scores de chaque entraînement, phrases générées, cartes d'attention)

## Lancer le code

1. Installer les librairies :
```bash
pip install -r requirements.txt
```

2. Mettre dans `f8k/` les images de Flickr8k (dossier `Images/`) et le fichier `dataset_flickr8k.json` (découpage de Karpathy).

3. Préparer les données (une seule fois) :
```bash
cd f8k
export PYTHONPATH=../src
python -m shared.prepare_data --karpathy_json dataset_flickr8k.json
python -m shared.extract_features --img_dir Images
```

4. Entraîner et tester un LSTM :
```bash
python -m lstm.attention_lstm --epochs 10                  # avec attention
python -m lstm.attention_lstm --epochs 10 --no_attention   # sans attention
```

5. Voir les résultats :
```bash
python -m shared.runlog                # tableau de tous les entraînements
python -m lstm.attention_maps --n 10   # cartes d'attention
```

Toutes les expériences des LSTM d'un coup : `bash ../scripts/run_D.sh`
