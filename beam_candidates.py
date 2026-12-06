"""Beam search sur un checkpoint de la partie D (attention_lstm.py) : k candidats par image.

Pour chaque taille de beam k donnée :
  - les k candidats de chaque image, au format attendu par clip_rerank.py :
        {image_id: [{"caption": "...", "logprob": -7.3}, ...]}
    triés du meilleur au moins bon, donc le 1er candidat = le choix de la beam search
  - la meilleure caption de chaque image (format de evaluate.py), ses scores, et un run
    dans results/runs/ (nom : <checkpoint>_beam<k>), pour comparer avec le glouton dans le tableau

Le "meilleur" candidat est celui qui a la plus grande log-proba divisée par sa longueur :
sans cette division, la beam search préfère les phrases courtes (chaque mot ajouté fait baisser la log-proba).
Avec k = 1, on retrouve le glouton de attention_lstm.py.

Usage (depuis le dossier du dataset, ex. f8k/) :
    python ../beam_candidates.py --ckpt checkpoints/D_attn_s42.pt --k 3 5
    python ../beam_candidates.py --ckpt checkpoints/D_showtell_s42.pt --k 3 5
Puis, pour le reranking CLIP :
    python ../clip_rerank.py --cands results/attention_lstm/preds/cands_D_attn_s42_beam5_test.json \
        --out results/attention_lstm/preds/preds_D_attn_s42_rerank_test.json --eval --no_meteor
"""
import argparse
import json
from pathlib import Path

import torch

from attention_lstm import AttentionCaptioner, get_device, load_grid
from common import Vocab, load_splits
from evaluate import evaluate
from runlog import RunLogger


@torch.no_grad()
def beam_search(model, feats, vocab, k=10, max_len=22):
    """Beam search pour UNE image. feats : [1, 49, 2048].
    Renvoie une liste [(logprob, [ids des mots sans <end>]), ...] triée du meilleur au moins bon
    (logprob divisée par la longueur, voir plus haut).
    Quand un candidat finit par <end>, il est mis de côté et le nombre de beams actifs diminue."""
    device = feats.device
    k_active = k
    h, c = model.init_state(feats)
    prev = torch.full((1,), vocab.start_id, dtype=torch.long, device=device)
    seqs = [[]]
    scores = torch.zeros(1, device=device)
    f = feats
    finished = []

    for _ in range(max_len):
        logits, h, c, _ = model.step(f, prev, h, c)
        logp = torch.log_softmax(logits, dim=1)  # [nb_beams, V]
        V = logp.size(1)
        total = (scores.unsqueeze(1) + logp).view(-1)
        top_scores, top_idx = total.topk(k_active)

        keep, new_prev, new_scores, new_seqs = [], [], [], []
        for s, i in zip(top_scores.tolist(), top_idx.tolist()):
            b, w = i // V, i % V
            if w == vocab.end_id:
                finished.append((s, seqs[b]))
            else:
                keep.append(b)
                new_prev.append(w)
                new_scores.append(s)
                new_seqs.append(seqs[b] + [w])
        k_active = len(keep)
        if k_active == 0:
            break
        idx = torch.tensor(keep, device=device)
        h, c = h[idx], c[idx]
        f = feats.expand(k_active, -1, -1)
        prev = torch.tensor(new_prev, dtype=torch.long, device=device)
        scores = torch.tensor(new_scores, device=device)
        seqs = new_seqs

    # beams encore actifs quand on atteint max_len : on les garde tels quels
    finished += [(s, q) for s, q in zip(scores.tolist(), seqs)] if k_active > 0 else []
    # tri par log-proba divisée par la longueur (+1 pour le <end>)
    return sorted(finished, key=lambda x: -x[0] / (len(x[1]) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/D_attn.pt")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--k", type=int, nargs="+", default=[10], help="une ou plusieurs tailles de beam, ex. --k 3 5")
    ap.add_argument("--max_len", type=int, default=None, help="défaut : celui de l'entraînement")
    ap.add_argument("--no_meteor", action="store_true")
    a = ap.parse_args()

    device = get_device()
    ckpt = torch.load(a.ckpt, map_location=device)
    cfg = ckpt["config"]
    vocab = Vocab.load()
    model = AttentionCaptioner(
        len(vocab), emb_dim=cfg["emb_dim"], hidden=cfg["hidden"], att_dim=cfg["att_dim"],
        dropout=cfg["dropout"], use_attention=not cfg["no_attention"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    max_len = a.max_len or cfg["max_len"]

    grid, row = load_grid()
    ids = load_splits()[a.split]
    out_dir = Path("results/attention_lstm/preds")
    out_dir.mkdir(parents=True, exist_ok=True)

    for k in a.k:
        name = f"{Path(a.ckpt).stem}_beam{k}"
        with RunLogger(name, model=model, ckpt=a.ckpt, beam=k, max_len=max_len, split=a.split) as run:
            cands = {}
            preds = {}
            for n, img_id in enumerate(ids, 1):
                feats = grid[[row[img_id]]].float().to(device)
                beams = beam_search(model, feats, vocab, k=k, max_len=max_len)
                cands[img_id] = [{"caption": vocab.decode(seq), "logprob": round(lp, 4)} for lp, seq in beams]
                preds[img_id] = cands[img_id][0]["caption"]
                if n % 200 == 0:
                    print(f"  beam {k} : {n}/{len(ids)} images")

            json.dump(cands, open(out_dir / f"cands_{name}_{a.split}.json", "w"), indent=1)
            json.dump(preds, open(out_dir / f"preds_{name}_{a.split}.json", "w"), indent=1)
            print(f"{len(cands)} images, {k} candidats max par image -> {out_dir}")
            first = ids[0]
            for c in cands[first]:
                print(f"  {c['logprob']:8.2f}  {c['caption']}")

            scores = evaluate(preds, use_meteor=not a.no_meteor, use_clipscore=True)
            print(name, ":", json.dumps(scores))
            run.add(**scores)


if __name__ == "__main__":
    main()
