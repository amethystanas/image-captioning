# LSTM avec attention (Show, Attend and Tell) et, avec --no_attention, la baseline Show and Tell.
# Entrée : la grille 7x7 de ResNet-50 (49 zones de 2048) calculée par extract_features.py.
#
# Usage (depuis f8k/) :
#   python -m lstm.attention_lstm --epochs 10
#   python -m lstm.attention_lstm --epochs 10 --no_attention
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from shared.common import DATA_DIR, Vocab, get_device, load_captions, load_splits, set_seed
from shared.evaluate import evaluate
from shared.runlog import RunLogger


class Attention(nn.Module):
    """score de chaque zone = w * tanh(W_f * zone + W_h * h)"""

    def __init__(self, feat_dim, hidden, att_dim):
        super().__init__()
        self.feat_proj = nn.Linear(in_features=feat_dim, out_features=att_dim)
        self.h_proj = nn.Linear(in_features=hidden, out_features=att_dim)
        self.score = nn.Linear(in_features=att_dim, out_features=1)

    def forward(self, feats, h):
        # feats : [B, 49, 2048], h : [B, hidden]
        a = self.feat_proj(feats)
        b = self.h_proj(h).unsqueeze(1)
        e = self.score(torch.tanh(a + b)).squeeze(2)  # un score par zone : [B, 49]
        alpha = torch.softmax(e, dim=1)  # poids des zones, somme = 1
        context = (feats * alpha.unsqueeze(2)).sum(dim=1)  # moyenne pondérée des zones : [B, 2048]
        return context, alpha


class AttentionCaptioner(nn.Module):
    def __init__(self, vocab_size, feat_dim=2048, emb_dim=256, hidden=512, att_dim=256,
                 dropout=0.5, use_attention=True):
        super().__init__()
        self.use_attention = use_attention
        self.embed = nn.Embedding(num_embeddings=vocab_size, embedding_dim=emb_dim)
        self.init_h = nn.Linear(in_features=feat_dim, out_features=hidden)
        self.init_c = nn.Linear(in_features=feat_dim, out_features=hidden)
        if use_attention:
            self.attention = Attention(feat_dim, hidden, att_dim)
            # entrée du LSTM = mot + contexte visuel
            self.lstm = nn.LSTMCell(input_size=emb_dim + feat_dim, hidden_size=hidden)
        else:
            # Show and Tell : entrée du LSTM = juste le mot
            self.lstm = nn.LSTMCell(input_size=emb_dim, hidden_size=hidden)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(in_features=hidden, out_features=vocab_size)

    def init_state(self, feats):
        mean = feats.mean(dim=1)
        return self.init_h(mean), self.init_c(mean)

    def step(self, feats, word, h, c):
        """Un pas : le mot courant donne les scores du mot suivant."""
        if self.use_attention:
            context, alpha = self.attention(feats, h)
            x = torch.cat([self.embed(word), context], dim=1)
        else:
            # pas d'attention : alpha uniforme, juste pour renvoyer la même chose dans les deux cas
            alpha = torch.full((feats.size(0), feats.size(1)), 1.0 / feats.size(1), device=feats.device)
            x = self.embed(word)
        h, c = self.lstm(x, (h, c))
        logits = self.fc(self.dropout(h))
        return logits, h, c, alpha

    def forward(self, feats, caps):
        """Teacher forcing : on donne le vrai mot t pour prédire le mot t+1."""
        h, c = self.init_state(feats)
        all_logits = []
        all_alphas = []
        for t in range(caps.size(1) - 1):
            logits, h, c, alpha = self.step(feats, caps[:, t], h, c)
            all_logits.append(logits)
            all_alphas.append(alpha)
        return torch.stack(all_logits, dim=1), torch.stack(all_alphas, dim=1)

    @torch.no_grad()
    def greedy(self, feats, start_id, end_id, max_len=20):
        """Décodage glouton : à chaque pas on prend le mot le plus probable."""
        h, c = self.init_state(feats)
        word = torch.full((feats.size(0),), start_id, dtype=torch.long, device=feats.device)
        words = []
        alphas = []
        for _ in range(max_len):
            logits, h, c, alpha = self.step(feats, word, h, c)
            word = logits.argmax(dim=1)
            words.append(word)
            alphas.append(alpha)
        return torch.stack(words, dim=1), torch.stack(alphas, dim=1)


def build_model(cfg, vocab_size):
    """Recrée le modèle à partir de la config sauvegardée dans un checkpoint."""
    return AttentionCaptioner(vocab_size, emb_dim=cfg["emb_dim"], hidden=cfg["hidden"], att_dim=cfg["att_dim"],
                              dropout=cfg["dropout"], use_attention=not cfg["no_attention"])


def load_grid():
    feats = torch.load(DATA_DIR / "features" / "resnet50.pt")
    row = {img_id: k for k, img_id in enumerate(feats["ids"])}
    return feats["grid"], row


def make_pairs(image_ids, captions, vocab, max_len):
    """Une paire (image, caption) par caption, donc 5 paires par image."""
    pairs = []
    for img_id in image_ids:
        for cap in captions[img_id]:
            pairs.append((img_id, vocab.encode(cap, max_len=max_len)))
    return pairs


def make_batch(pairs, grid, row, pad_id, device):
    longest = max(len(ids) for _, ids in pairs)
    caps = torch.full((len(pairs), longest), pad_id, dtype=torch.long)
    for k, (_, ids) in enumerate(pairs):
        caps[k, : len(ids)] = torch.tensor(ids)
    rows = [row[img_id] for img_id, _ in pairs]
    feats = grid[rows].float()
    return feats.to(device), caps.to(device)


def generate(model, image_ids, grid, row, vocab, device, batch_size=100, max_len=20):
    """Renvoie {image_id: caption} au format attendu par evaluate.py."""
    model.eval()
    preds = {}
    for s in range(0, len(image_ids), batch_size):
        ids = image_ids[s : s + batch_size]
        feats = grid[[row[i] for i in ids]].float().to(device)
        words, _ = model.greedy(feats, vocab.start_id, vocab.end_id, max_len)
        for img_id, w in zip(ids, words.cpu()):
            preds[img_id] = vocab.decode(w)
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--emb_dim", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--att_dim", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--att_reg", type=float, default=1.0, help="lambda de la pénalité d'attention (0 = sans)")
    ap.add_argument("--max_len", type=int, default=22, help="longueur max des captions, <start> et <end> compris")
    ap.add_argument("--no_attention", action="store_true", help="baseline Show and Tell")
    ap.add_argument("--train_frac", type=float, default=1.0, help="part des images train utilisées")
    ap.add_argument("--n_train", type=int, default=None, help="n'utiliser que n images train (test rapide)")
    ap.add_argument("--no_meteor", action="store_true", help="ne pas calculer METEOR (demande Java)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default=None, help="nom du run (défaut : D_attn ou D_showtell)")
    args = ap.parse_args()

    name = args.name
    if name is None:
        name = "D_showtell" if args.no_attention else "D_attn"

    set_seed(args.seed)
    device = get_device()
    print("device :", device, "| run :", name)

    vocab = Vocab.load()
    splits = load_splits()
    captions = load_captions()
    grid, row = load_grid()

    train_ids = splits["train"]
    val_ids = splits["val"]
    test_ids = splits["test"]
    if args.train_frac < 1.0:
        train_ids = train_ids[: int(len(train_ids) * args.train_frac)]
    if args.n_train is not None:
        train_ids = train_ids[: args.n_train]
        val_ids = val_ids[:200]
        test_ids = test_ids[:200]
    train_pairs = make_pairs(train_ids, captions, vocab, args.max_len)
    print(len(train_ids), "images,", len(train_pairs), "paires (image, caption) pour l'entraînement")

    model = AttentionCaptioner(len(vocab), emb_dim=args.emb_dim, hidden=args.hidden, att_dim=args.att_dim,
                               dropout=args.dropout, use_attention=not args.no_attention).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=vocab.pad_id)

    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(exist_ok=True)
    ckpt_path = ckpt_dir / f"{name}.pt"
    results_dir = Path("results") / "attention_lstm" / "preds"
    results_dir.mkdir(parents=True, exist_ok=True)

    config = dict(vars(args))
    del config["name"]  # déjà donné à RunLogger
    with RunLogger(name, model=model, **config) as run:
        best_cider = -1.0
        best_epoch = -1
        history = []
        for epoch in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(len(train_pairs)).tolist()
            total_loss = 0.0
            n_batches = 0
            for s in range(0, len(perm), args.batch_size):
                batch = [train_pairs[k] for k in perm[s : s + args.batch_size]]
                feats, caps = make_batch(batch, grid, row, vocab.pad_id, device)

                logits, alphas = model(feats, caps)
                targets = caps[:, 1:]  # à chaque pas, on prédit le mot suivant
                loss = loss_fn(logits.reshape(-1, logits.size(2)), targets.reshape(-1))

                if args.att_reg > 0 and not args.no_attention:
                    # pénalité : chaque zone doit être regardée à peu près une fois sur la phrase
                    # (on ne compte pas les pas de padding)
                    mask = (targets != vocab.pad_id).float().unsqueeze(2)
                    att_sum = (alphas * mask).sum(dim=1)
                    loss = loss + args.att_reg * ((1.0 - att_sum) ** 2).mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

                total_loss += loss.item()
                n_batches += 1
                if n_batches % 100 == 0:
                    print(f"  epoch {epoch} batch {n_batches} loss {total_loss / n_batches:.3f}")

            # on garde l'epoch qui a le meilleur CIDEr sur val
            val_preds = generate(model, val_ids, grid, row, vocab, device, max_len=args.max_len)
            val_scores = evaluate(val_preds, use_meteor=False, use_clipscore=False)
            train_loss = total_loss / n_batches
            print(f"epoch {epoch} : train loss {train_loss:.3f}, val BLEU-4 {val_scores['BLEU-4']}, val CIDEr {val_scores['CIDEr']}")
            print("  exemple :", val_ids[0], "->", val_preds[val_ids[0]])
            history.append({"epoch": epoch, "train_loss": round(train_loss, 4),
                            "val_BLEU-4": val_scores["BLEU-4"], "val_CIDEr": val_scores["CIDEr"]})

            if val_scores["CIDEr"] > best_cider:
                best_cider = val_scores["CIDEr"]
                best_epoch = epoch
                torch.save({"state_dict": model.state_dict(), "config": vars(args)}, ckpt_path)
                print("  -> meilleur modèle sauvegardé :", ckpt_path)

        # test avec le meilleur modèle
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        test_preds = generate(model, test_ids, grid, row, vocab, device, max_len=args.max_len)
        preds_path = results_dir / f"preds_{name}_test.json"
        json.dump(test_preds, open(preds_path, "w"), indent=1)
        test_scores = evaluate(test_preds, use_meteor=not args.no_meteor, use_clipscore=True)
        print("TEST :", json.dumps(test_scores, indent=2))

        run.add(**test_scores)
        run.add(best_epoch=best_epoch, best_val_CIDEr=best_cider, history=history)


if __name__ == "__main__":
    main()
