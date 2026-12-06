#!/bin/bash
# Partie D (attention) et baseline (Show and Tell) : tous les runs, pour un dataset.
# A lancer DEPUIS le dossier du dataset (f8k/, f30k/ ou coco/), par exemple :
#   cd f8k
#   bash ../run_D.sh
# Le dossier doit contenir Images/ et data/ (prepare_data.py et extract_features.py déjà lancés).
# Chaque run est enregistré dans results/runs/ (voir : python ../runlog.py)
set -e
CODE=..        # dossier où sont les scripts Python
EPOCHS=10

# 1) comparaison principale : attention / baseline Show and Tell, 3 seeds (test en glouton)
for SEED in 42 1 2; do
    python $CODE/attention_lstm.py --epochs $EPOCHS --seed $SEED --name D_attn_s$SEED
    python $CODE/attention_lstm.py --epochs $EPOCHS --seed $SEED --no_attention --name D_showtell_s$SEED
done

# 2) beam search (taille 3 et 5) sur ces 6 modèles
for SEED in 42 1 2; do
    python $CODE/beam_candidates.py --ckpt checkpoints/D_attn_s$SEED.pt --k 3 5
    python $CODE/beam_candidates.py --ckpt checkpoints/D_showtell_s$SEED.pt --k 3 5
done

# 3) ablation : % des images d'entraînement (val et test restent complets)
for FRAC in 0.25 0.5; do
    python $CODE/attention_lstm.py --epochs $EPOCHS --train_frac $FRAC --name D_attn_frac$FRAC
    python $CODE/attention_lstm.py --epochs $EPOCHS --train_frac $FRAC --no_attention --name D_showtell_frac$FRAC
done

# 4) réglages du modèle à attention (un paramètre à la fois, à comparer avec D_attn_s42)
python $CODE/attention_lstm.py --epochs $EPOCHS --att_reg 0 --name D_attn_noreg
python $CODE/attention_lstm.py --epochs $EPOCHS --lr 1e-3 --name D_attn_lr1e-3
python $CODE/attention_lstm.py --epochs $EPOCHS --dropout 0.3 --name D_attn_drop0.3
python $CODE/attention_lstm.py --epochs $EPOCHS --hidden 1024 --name D_attn_h1024

# 5) cartes d'attention + captions à montrer
python $CODE/attention_maps.py --ckpt checkpoints/D_attn_s42.pt --n 20
python $CODE/show_captions.py --preds results/attention_lstm/preds/preds_D_showtell_s42_test.json results/attention_lstm/preds/preds_D_attn_s42_test.json results/attention_lstm/preds/preds_D_attn_s42_beam5_test.json --n 10 --random

python $CODE/runlog.py
