# Beam search pour le LSTM à attention de la partie D (attention_lstm.py).
#
# Même modèle, mêmes poids : seule la génération change. Au lieu de prendre à chaque pas
# le mot le plus probable (greedy), on garde les k débuts de phrase les plus probables
# et on les prolonge tous ; à la fin on choisit la phrase complète de meilleur score.
# Avec k = 1, on retrouve exactement le greedy de attention_lstm.py.
#
# Le score d'une phrase est la somme des log-probabilités de ses mots, divisée par
# longueur ** length_penalty : sans cette division (length_penalty = 0), le beam search
# préfère les phrases courtes, puisque chaque mot ajouté fait baisser le score.
#
# A lancer depuis le dossier du dataset, avec un checkpoint de attention_lstm.py :
#   cd f8k
#   python ../attention_beam.py --ckpt checkpoints/D_attn_s42.pt --beam 1 3 5
#   python ../attention_beam.py --ckpt checkpoints/D_attn_s42.pt --beam 5 --split val --length_penalty 0 0.5 1
#
# Pour chaque réglage : les légendes dans results/attention_lstm/preds/, les k candidats
# par image (avec leur log-probabilité, au format de clip_rerank.py) et un run dans
# results/runs/ (voir : python ../runlog.py).
import argparse
import json
from pathlib import Path

import torch

from attention_lstm import AttentionCaptioner, get_device, load_grid
from common import Vocab, load_splits
from evaluate import evaluate
from runlog import RunLogger


@torch.no_grad()
def beam_search(model, feats, start_id, end_id, beam_size=5, max_len=20, length_penalty=1.0):
    """Beam search sur un batch d'images.

    feats : [B, 49, 2048]. Renvoie (tokens, logprobs, scores), triés du meilleur au moins bon :
      tokens   [B, k, T]  les mots générés (après <end>, la suite n'a pas de sens : Vocab.decode s'arrête au <end>)
      logprobs [B, k]     somme des log-probabilités des mots jusqu'au <end> compris
      scores   [B, k]     logprobs / longueur ** length_penalty, le critère de choix
    """
    B, k = feats.size(0), beam_size
    vocab_size = model.fc.out_features
    device = feats.device

    # Chaque image est recopiée k fois : une ligne par hypothèse, [B * k, ...]
    feats_k = feats.repeat_interleave(k, dim=0)
    h, c = model.init_state(feats_k)
    word = torch.full((B * k,), start_id, dtype=torch.long, device=device)

    # Au départ les k hypothèses sont identiques (<start>) : on n'en garde qu'une,
    # sinon le premier pas renverrait k fois le même mot.
    logprobs = torch.full((B, k), float("-inf"), device=device)
    logprobs[:, 0] = 0.0
    tokens = torch.zeros((B, k, 0), dtype=torch.long, device=device)
    lengths = torch.zeros((B, k), dtype=torch.long, device=device)
    finished = torch.zeros((B, k), dtype=torch.bool, device=device)

    # Une hypothèse terminée ne peut plus que "rajouter" <end>, sans changer son score.
    frozen = torch.full((vocab_size,), float("-inf"), device=device)
    frozen[end_id] = 0.0

    for _ in range(max_len):
        logits, h, c, _ = model.step(feats_k, word, h, c)
        step_logp = torch.log_softmax(logits.float(), dim=1).view(B, k, vocab_size)
        step_logp = torch.where(finished.unsqueeze(2), frozen, step_logp)

        # Les k meilleures suites parmi les k * V possibles, pour chaque image
        total = (logprobs.unsqueeze(2) + step_logp).view(B, k * vocab_size)
        logprobs, index = total.topk(k, dim=1)
        parent = index // vocab_size  # de quelle hypothèse vient chaque suite
        new_word = index % vocab_size

        was_finished = finished.gather(1, parent)
        tokens = torch.cat([tokens.gather(1, parent.unsqueeze(2).expand(-1, -1, tokens.size(2))),
                            new_word.unsqueeze(2)], dim=2)
        lengths = lengths.gather(1, parent) + (~was_finished).long()
        finished = was_finished | (new_word == end_id)

        rows = (parent + torch.arange(B, device=device).unsqueeze(1) * k).view(-1)
        h, c = h[rows], c[rows]
        word = new_word.view(-1)
        if finished.all():
            break

    scores = logprobs / lengths.clamp(min=1).float() ** length_penalty
    scores, order = scores.sort(dim=1, descending=True)
    tokens = tokens.gather(1, order.unsqueeze(2).expand(-1, -1, tokens.size(2)))
    return tokens, logprobs.gather(1, order), scores


def generate_beam(model, image_ids, grid, row, vocab, device, beam_size, max_len, length_penalty,
                  batch_size=50):
    """Renvoie ({image_id: caption}, {image_id: [k candidats avec leur logprob]})."""
    model.eval()
    preds, cands = {}, {}
    for s in range(0, len(image_ids), batch_size):
        ids = image_ids[s : s + batch_size]
        feats = grid[[row[i] for i in ids]].float().to(device)
        tokens, logprobs, _ = beam_search(model, feats, vocab.start_id, vocab.end_id,
                                          beam_size, max_len, length_penalty)
        for img_id, toks, lps in zip(ids, tokens.cpu(), logprobs.cpu()):
            options = [{"caption": vocab.decode(t), "logprob": round(float(lp), 4)}
                       for t, lp in zip(toks, lps) if lp > float("-inf")]
            preds[img_id] = options[0]["caption"]
            cands[img_id] = options
    return preds, cands


def load_model(ckpt_path, vocab, device):
    """Recrée le modèle d'un checkpoint de attention_lstm.py (avec sa config d'entraînement)."""
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["config"]
    model = AttentionCaptioner(len(vocab), emb_dim=cfg["emb_dim"], hidden=cfg["hidden"],
                               att_dim=cfg["att_dim"], dropout=cfg["dropout"],
                               use_attention=not cfg["no_attention"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="checkpoint écrit par attention_lstm.py")
    ap.add_argument("--beam", type=int, nargs="+", default=[1, 3, 5], help="tailles de beam à tester")
    ap.add_argument("--length_penalty", type=float, nargs="+", default=[1.0])
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--max_len", type=int, default=None, help="défaut : celui de l'entraînement")
    ap.add_argument("--batch_size", type=int, default=50)
    ap.add_argument("--no_meteor", action="store_true")
    ap.add_argument("--no_clipscore", action="store_true")
    ap.add_argument("--name", default=None, help="préfixe des runs (défaut : nom du checkpoint)")
    args = ap.parse_args()

    device = get_device()
    vocab = Vocab.load()
    image_ids = load_splits()[args.split]
    grid, row = load_grid()
    model, cfg = load_model(args.ckpt, vocab, device)
    max_len = args.max_len or cfg["max_len"]
    name = args.name or Path(args.ckpt).stem

    results_dir = Path("results") / "attention_lstm" / "preds"
    results_dir.mkdir(parents=True, exist_ok=True)
    table = []
    for k in args.beam:
        for lp in args.length_penalty:
            run_name = f"{name}_beam{k}" + ("" if lp == 1.0 else f"_lp{lp:g}")
            with RunLogger(run_name, model=model, ckpt=str(args.ckpt), beam_size=k, length_penalty=lp,
                           max_len=max_len, split=args.split, train_config=cfg) as run:
                preds, cands = generate_beam(model, image_ids, grid, row, vocab, device, k, max_len, lp,
                                             args.batch_size)
                json.dump(preds, open(results_dir / f"preds_{run_name}_{args.split}.json", "w"), indent=1)
                if k > 1:
                    json.dump(cands, open(results_dir / f"cands_{run_name}_{args.split}.json", "w"), indent=1)
                scores = evaluate(preds, use_meteor=not args.no_meteor, use_clipscore=not args.no_clipscore)
                run.add(**scores)
            table.append((run_name, scores))
            print(run_name, json.dumps(scores))

    cols = [c for c in ["BLEU-1", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr", "CLIPScore"] if c in table[0][1]]
    print("\nrun".ljust(28) + "".join(c.rjust(10) for c in cols))
    for run_name, scores in table:
        print(run_name.ljust(27) + "".join(str(scores[c]).rjust(10) for c in cols))


if __name__ == "__main__":
    main()
