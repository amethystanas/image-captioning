# Prépare les splits, les captions découpées en mots et le vocabulaire.
import argparse
import json
from collections import Counter
from pathlib import Path

from shared.common import DATA_DIR, SPECIALS, Vocab, tokenize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--karpathy_json", required=True, help="dataset_flickr8k.json (splits Karpathy)")
    ap.add_argument("--min_freq", type=int, default=5)
    args = ap.parse_args()

    data = json.loads(Path(args.karpathy_json).read_text())
    splits = {"train": [], "val": [], "test": []}
    captions = {}

    for img in data["images"]:
        split = "train" if img["split"] == "restval" else img["split"]
        image_id = img["filename"]
        caps = []
        for sentence in img["sentences"]:
            words = tokenize(sentence["raw"])
            if words:  # on retire les captions vides
                caps.append(words)
        captions[image_id] = caps
        splits[split].append(image_id)

    # vocabulaire construit seulement sur le train
    counter = Counter()
    for image_id in splits["train"]:
        for cap in captions[image_id]:
            counter.update(cap)
    words = sorted(w for w, c in counter.items() if c >= args.min_freq)
    vocab = Vocab(SPECIALS + words)

    DATA_DIR.mkdir(exist_ok=True)
    (DATA_DIR / "splits.json").write_text(json.dumps(splits))
    (DATA_DIR / "captions.json").write_text(json.dumps(captions))
    vocab.save(DATA_DIR / "vocab.json")

    n_caps = sum(len(captions[i]) for i in splits["train"])
    print({k: len(v) for k, v in splits.items()}, "images")
    print(f"{n_caps} captions train, vocab = {len(vocab)} mots (min_freq={args.min_freq})")
    lens = []
    for image_id in splits["train"]:
        for cap in captions[image_id]:
            lens.append(len(cap))
    print(f"longueur des captions : moy {sum(lens)/len(lens):.1f}, max {max(lens)}")


if __name__ == "__main__":
    main()