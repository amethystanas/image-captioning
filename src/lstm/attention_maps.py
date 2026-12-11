# Cartes d'attention mot par mot : pour chaque mot généré, on agrandit les poids alpha (7x7)
# à la taille de l'image et on les affiche par-dessus.
# Usage (depuis f8k/) : python -m lstm.attention_maps --ckpt checkpoints/D_attn.pt --n 5
import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # pas de fenêtre, on enregistre en PNG
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from lstm.attention_lstm import build_model, load_grid
from shared.common import Vocab, get_device, load_splits


def load_model(ckpt_path, vocab, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["config"]
    model = build_model(cfg, len(vocab))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), cfg


def plot_one(model, img_id, grid, row, vocab, img_dir, out_path, device, max_len):
    feats = grid[[row[img_id]]].float().to(device)
    words, alphas = model.greedy(feats, vocab.start_id, vocab.end_id, max_len)
    words = words[0].cpu().tolist()
    alphas = alphas[0].cpu()

    # on garde les mots jusqu'à <end>
    tokens = []
    for w in words:
        tokens.append(vocab.itos[w])
        if w == vocab.end_id:
            break

    # même recadrage que pour les features ResNet (resize 232, crop 224)
    crop = transforms.Compose([transforms.Resize(232), transforms.CenterCrop(224)])
    img = crop(Image.open(Path(img_dir) / img_id).convert("RGB"))

    n = len(tokens) + 1
    cols = 5
    lines = math.ceil(n / cols)
    fig, axes = plt.subplots(lines, cols, figsize=(3 * cols, 3 * lines), squeeze=False)
    axes = axes.flatten()
    for ax in axes:
        ax.axis("off")

    axes[0].imshow(img)
    axes[0].set_title("image")
    for k, tok in enumerate(tokens):
        a = alphas[k].reshape(7, 7).numpy()
        # agrandir 7x7 -> 224x224
        a_img = Image.fromarray((a / a.max() * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)
        axes[k + 1].imshow(img)
        axes[k + 1].imshow(np.array(a_img), cmap="jet", alpha=0.5)
        axes[k + 1].set_title(tok)

    fig.suptitle(img_id + " : " + vocab.decode(words))
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print("sauvegardé :", out_path, "->", vocab.decode(words))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/D_attn.pt")
    ap.add_argument("--img_dir", default="Images")
    ap.add_argument("--image", default=None, help="un image_id précis (sinon les n premières du test)")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--out_dir", default="results/attention_lstm/attention_maps")
    args = ap.parse_args()

    device = get_device()
    vocab = Vocab.load()
    model, cfg = load_model(args.ckpt, vocab, device)
    if not model.use_attention:
        print("[warn] ce modèle n'utilise pas l'attention : les cartes seront uniformes")
    grid, row = load_grid()

    if args.image is not None:
        ids = [args.image]
    else:
        ids = load_splits()["test"][: args.n]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for img_id in ids:
        out_path = out_dir / (Path(img_id).stem + ".png")
        plot_one(model, img_id, grid, row, vocab, args.img_dir, out_path, device, cfg["max_len"])


if __name__ == "__main__":
    main()
