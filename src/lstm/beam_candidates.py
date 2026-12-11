# Beam search sur un modèle entraîné par attention_lstm.py.
# Pour chaque image, on garde les k phrases de la beam search (fichier cands_*.json, pour clip_rerank.py)
# et la meilleure (fichier preds_*.json, pour evaluate.py).
# Usage (depuis f8k/) : python -m lstm.beam_candidates --ckpt checkpoints/D_attn_s42.pt --k 3 5
import argparse
import json
from pathlib import Path

import torch

from lstm.attention_lstm import build_model, load_grid
from shared.common import Vocab, get_device, load_splits
from shared.evaluate import evaluate
from shared.runlog import RunLogger


@torch.no_grad()
def beam_search(model, feats, vocab, k=10, max_len=22):
    """Beam search pour une image (feats : [1, 49, 2048]).
    Renvoie [(logprob, [ids des mots]), ...] du meilleur au moins bon."""
    device = feats.device
    h, c = model.init_state(feats)
    prev = torch.tensor([vocab.start_id], device=device)  # dernier mot de chaque phrase
    seqs = [[]]  # les phrases en cours
    scores = torch.zeros(1, device=device)  # log-proba de chaque phrase
    finished = []
    f = feats
    n_active = k  # nombre de phrases encore en cours

    for _ in range(max_len):
        logits, h, c, _ = model.step(f, prev, h, c)
        logp = torch.log_softmax(logits, dim=1)  # [nb phrases, taille du vocabulaire]
        V = logp.size(1)
        # score de chaque (phrase, mot suivant), mis à plat pour prendre les k meilleurs d'un coup
        total = (scores.unsqueeze(1) + logp).view(-1)
        top_scores, top_idx = total.topk(n_active)

        keep, new_prev, new_scores, new_seqs = [], [], [], []
        for s, i in zip(top_scores.tolist(), top_idx.tolist()):
            b = i // V  # numéro de la phrase
            w = i % V  # mot ajouté
            if w == vocab.end_id:
                finished.append((s, seqs[b]))  # phrase terminée
            else:
                keep.append(b)
                new_prev.append(w)
                new_scores.append(s)
                new_seqs.append(seqs[b] + [w])
        n_active = len(keep)
        if n_active == 0:
            break
        idx = torch.tensor(keep, device=device)
        h = h[idx]
        c = c[idx]
        f = feats.expand(n_active, -1, -1)
        prev = torch.tensor(new_prev, device=device)
        scores = torch.tensor(new_scores, device=device)
        seqs = new_seqs

    # les phrases pas finies à max_len sont gardées aussi
    if n_active > 0:
        for s, q in zip(scores.tolist(), seqs):
            finished.append((s, q))

    # meilleure phrase = plus grande log-proba divisée par la longueur (+1 pour <end>),
    # sinon les phrases courtes gagnent toujours
    finished.sort(key=lambda x: x[0] / (len(x[1]) + 1), reverse=True)
    return finished


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/D_attn.pt")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--k", type=int, nargs="+", default=[10], help="une ou plusieurs tailles de beam")
    ap.add_argument("--max_len", type=int, default=None, help="par défaut : celui de l'entraînement")
    ap.add_argument("--no_meteor", action="store_true")
    args = ap.parse_args()

    device = get_device()
    vocab = Vocab.load()
    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = ckpt["config"]
    model = build_model(cfg, len(vocab)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    max_len = args.max_len or cfg["max_len"]

    grid, row = load_grid()
    ids = load_splits()[args.split]
    out_dir = Path("results/attention_lstm/preds")
    out_dir.mkdir(parents=True, exist_ok=True)

    for k in args.k:
        name = f"{Path(args.ckpt).stem}_beam{k}"
        with RunLogger(name, model=model, ckpt=args.ckpt, beam=k, max_len=max_len, split=args.split) as run:
            cands = {}
            preds = {}
            for n, img_id in enumerate(ids, 1):
                feats = grid[[row[img_id]]].float().to(device)
                beams = beam_search(model, feats, vocab, k=k, max_len=max_len)
                cands[img_id] = []
                for lp, seq in beams:
                    cands[img_id].append({"caption": vocab.decode(seq), "logprob": round(lp, 4)})
                preds[img_id] = cands[img_id][0]["caption"]
                if n % 200 == 0:
                    print(f"  beam {k} : {n}/{len(ids)} images")

            json.dump(cands, open(out_dir / f"cands_{name}_{args.split}.json", "w"), indent=1)
            json.dump(preds, open(out_dir / f"preds_{name}_{args.split}.json", "w"), indent=1)
            print(len(cands), "images ->", out_dir)

            scores = evaluate(preds, use_meteor=not args.no_meteor, use_clipscore=True)
            print(name, ":", json.dumps(scores))
            run.add(**scores)


if __name__ == "__main__":
    main()
