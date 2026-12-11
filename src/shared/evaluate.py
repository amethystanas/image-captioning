# Calcule les métriques des captions générées : BLEU, METEOR, ROUGE-L, CIDEr et CLIPScore.
# Usage (depuis f8k/) : python -m shared.evaluate --preds preds.json [--no_meteor] [--no_clipscore]
import argparse
import json
import shutil

import torch

from shared.common import CLIP_NAME, DATA_DIR, get_device, load_captions, tokenize


def prepare(preds, captions):
    """Met les captions générées et les captions humaines au format de pycocoevalcap."""
    for img_id in preds:
        if img_id not in captions:
            raise ValueError(f"image inconnue : {img_id}")
    res = {}
    gts = {}
    for img_id, cap in preds.items():
        res[img_id] = [" ".join(tokenize(cap))]
        gts[img_id] = [" ".join(c) for c in captions[img_id]]
    return gts, res


@torch.no_grad()
def clipscore(preds, device, feats_path=DATA_DIR / "features" / "clip_vit_b32.pt"):
    """CLIPScore (Hessel et al. 2021) = 2.5 * max(cos(image, "A photo depicts " + caption), 0)."""
    from transformers import CLIPModel, CLIPTokenizer

    feats = torch.load(feats_path)
    row = {}
    for k, img_id in enumerate(feats["ids"]):
        row[img_id] = k
    model = CLIPModel.from_pretrained(CLIP_NAME).to(device).eval()
    tok = CLIPTokenizer.from_pretrained(CLIP_NAME)

    ids = list(preds)
    img = feats["embeds"][[row[i] for i in ids]].float().to(device)
    img = img / img.norm(dim=-1, keepdim=True)
    texts = ["A photo depicts " + preds[i] for i in ids]

    scores = []
    for s in range(0, len(ids), 256):
        t = tok(texts[s : s + 256], padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        out = model.text_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"])
        txt = model.text_projection(out.pooler_output)
        txt = txt / txt.norm(dim=-1, keepdim=True)
        cos = (img[s : s + 256] * txt).sum(dim=-1)
        scores.append(2.5 * cos.clamp(min=0))
    return torch.cat(scores).mean().item()


def evaluate(preds, use_meteor=True, use_clipscore=True):
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    gts, res = prepare(preds, load_captions())
    out = {}
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    for n in range(4):
        out[f"BLEU-{n + 1}"] = bleu[n]
    out["ROUGE-L"], _ = Rouge().compute_score(gts, res)
    out["CIDEr"], _ = Cider().compute_score(gts, res)

    # METEOR a besoin de Java
    if use_meteor and shutil.which("java") is None:
        print("[warn] Java introuvable : METEOR ignoré (utilise --no_meteor pour masquer ce message)")
        out["METEOR"] = None
        use_meteor = False
    if use_meteor:
        try:
            from pycocoevalcap.meteor.meteor import Meteor

            out["METEOR"], _ = Meteor().compute_score(gts, res)
        except Exception as e:
            print("[warn] METEOR indisponible :", e)
            out["METEOR"] = None

    if use_clipscore:
        out["CLIPScore"] = clipscore(preds, get_device())
    out["n_images"] = len(preds)

    for k, v in out.items():
        if isinstance(v, float):
            out[k] = round(float(v), 4)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no_meteor", action="store_true")
    ap.add_argument("--no_clipscore", action="store_true")
    args = ap.parse_args()

    preds = json.load(open(args.preds))
    scores = evaluate(preds, use_meteor=not args.no_meteor, use_clipscore=not args.no_clipscore)
    print(json.dumps(scores, indent=2))
    if args.out:
        json.dump(scores, open(args.out, "w"), indent=2)
