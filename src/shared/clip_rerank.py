# Reranking CLIP : la beam search propose plusieurs phrases par image, CLIP donne un score
# à chacune (proximité avec l'image) et on garde la meilleure.
#
# Entrée (--cands) : {image_id: [candidat, ...]}, un candidat est soit une phrase,
# soit {"caption": ..., "logprob": ...} (fichiers cands_*.json de beam_candidates.py).
# Le 1er candidat de chaque liste est le choix normal de la beam search.
# Sortie (--out) : {image_id: caption}, au format de evaluate.py.
#
# Usage (depuis f8k/) : python -m shared.clip_rerank --cands cands_test.json --out preds_reranked.json --eval --no_meteor
import argparse
import json

import torch

from shared.common import CLIP_NAME, DATA_DIR, get_device, tokenize


def load_cands(path):
    """Renvoie {image_id: [(caption, logprob), ...]} (logprob = None s'il n'est pas donné)."""
    raw = json.load(open(path))
    cands = {}
    for img_id, lst in raw.items():
        cands[img_id] = []
        for c in lst:
            if isinstance(c, str):
                cands[img_id].append((c, None))
            else:
                cands[img_id].append((c["caption"], c.get("logprob")))
    return cands


@torch.no_grad()
def clip_scores(cands, device, feats_path=DATA_DIR / "features" / "clip_vit_b32.pt", bs=256):
    """Renvoie {image_id: [score CLIP de chaque candidat]}, score = 2.5 * max(cos, 0) comme le CLIPScore."""
    from transformers import CLIPModel, CLIPTokenizer

    feats = torch.load(feats_path)
    row = {}
    for k, img_id in enumerate(feats["ids"]):
        row[img_id] = k
    model = CLIPModel.from_pretrained(CLIP_NAME).to(device).eval()
    tok = CLIPTokenizer.from_pretrained(CLIP_NAME)

    # tous les candidats à la suite : (image_id, numéro du candidat, texte)
    items = []
    for img_id, lst in cands.items():
        for k, (cap, _) in enumerate(lst):
            items.append((img_id, k, "A photo depicts " + cap))

    scores = {}
    for img_id, lst in cands.items():
        scores[img_id] = [0.0] * len(lst)

    for s in range(0, len(items), bs):
        batch = items[s : s + bs]
        texts = [x[2] for x in batch]
        t = tok(texts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        out = model.text_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"])
        txt = model.text_projection(out.pooler_output)
        txt = txt / txt.norm(dim=-1, keepdim=True)
        img = feats["embeds"][[row[x[0]] for x in batch]].float().to(device)
        img = img / img.norm(dim=-1, keepdim=True)
        sc = 2.5 * (img * txt).sum(dim=-1).clamp(min=0)
        for (img_id, k, _), v in zip(batch, sc.tolist()):
            scores[img_id][k] = v
    return scores


def rerank(cands, scores, alpha=0.0):
    """Pour chaque image, garde le candidat au meilleur score.
    score = CLIP + alpha * (logprob moyen par mot). Avec alpha = 0 : CLIP seul."""
    best = {}
    for img_id, lst in cands.items():
        best_k = 0
        best_score = None
        for k, (cap, lp) in enumerate(lst):
            s = scores[img_id][k]
            if alpha > 0 and lp is not None:
                s += alpha * lp / max(1, len(tokenize(cap)))
            if best_score is None or s > best_score:
                best_k = k
                best_score = s
        best[img_id] = lst[best_k][0]
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--eval", action="store_true", help="évalue la beam search seule et le reranking")
    ap.add_argument("--no_meteor", action="store_true")
    args = ap.parse_args()

    cands = load_cands(args.cands)
    scores = clip_scores(cands, get_device())
    reranked = rerank(cands, scores, args.alpha)
    baseline = {}
    for img_id, lst in cands.items():
        baseline[img_id] = lst[0][0]

    changed = 0
    for img_id in cands:
        if reranked[img_id] != baseline[img_id]:
            changed += 1
    print(f"{changed}/{len(cands)} captions changées par le reranking")
    json.dump(reranked, open(args.out, "w"), indent=1)

    if args.eval:
        from shared.evaluate import evaluate

        print("beam search seule :", evaluate(baseline, use_meteor=not args.no_meteor))
        print("reranking CLIP    :", evaluate(reranked, use_meteor=not args.no_meteor))
        print("Le CLIPScore monte forcément (CLIP choisit la phrase) : regarder surtout CIDEr / BLEU.")


if __name__ == "__main__":
    main()
