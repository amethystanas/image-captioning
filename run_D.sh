#!/bin/bash
# Partie D : tous les runs du modèle à attention, pour un dataset.
# A lancer DEPUIS le dossier du dataset (f8k/, f30k/ ou coco/), par exemple :
#   cd f8k
#   bash ../run_D.sh
# Le dossier doit contenir Images/ et data/ (prepare_data.py et extract_features.py déjà lancés).
# Chaque run est enregistré dans results/runs/ (voir : python ../runlog.py)
set -e
CODE=..        # dossier où sont les scripts Python
EPOCHS=10

# 1) comparaison principale : avec / sans attention, 3 seeds
for SEED in 42 1 2; do
    python $CODE/attention_lstm.py --epochs $EPOCHS --seed $SEED --name D_attn_s$SEED
    python $CODE/attention_lstm.py --epochs $EPOCHS --seed $SEED --no_attention --name D_noattn_s$SEED
done

# 2) réglages (un paramètre à la fois par rapport à D_attn)
python $CODE/attention_lstm.py --epochs $EPOCHS --att_reg 0 --name D_attn_noreg
python $CODE/attention_lstm.py --epochs $EPOCHS --lr 1e-3 --name D_attn_lr1e-3
python $CODE/attention_lstm.py --epochs $EPOCHS --dropout 0.3 --name D_attn_drop0.3
python $CODE/attention_lstm.py --epochs $EPOCHS --hidden 1024 --name D_attn_h1024

# 3) cartes d'attention + captions à montrer
python $CODE/attention_maps.py --ckpt checkpoints/D_attn_s42.pt --n 20
python $CODE/show_captions.py --preds results/attention_lstm/preds/preds_D_attn_s42_test.json results/attention_lstm/preds/preds_D_noattn_s42_test.json --n 10 --random

python $CODE/runlog.py
