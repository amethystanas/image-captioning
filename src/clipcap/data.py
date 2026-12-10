"""Flickr8k captions and splits, cached CLIP embeddings, training examples."""

import re
import urllib.request
import zipfile
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

BASE_URL = "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k"
IMAGES_DIR = "Flicker8k_Dataset"  # the typo is upstream's
CAPTIONS_FILE = "Flickr8k.token.txt"
SPLIT_FILES = {
    split: f"Flickr_8k.{name}Images.txt"
    for split, name in (("train", "train"), ("val", "dev"), ("test", "test"))
}


def clean_caption(text):
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    return text.rstrip(" .").strip()


def load_flickr8k(root):
    """Return the images directory, {image: captions} and {split: images}."""
    root = Path(root)
    captions = {}
    for line in (root / CAPTIONS_FILE).read_text(encoding="utf-8").splitlines():
        match = re.match(r"^(.+?)#\d+\t(.*)$", line)
        if match and (caption := clean_caption(match[2])):
            captions.setdefault(match[1].strip(), []).append(caption)
    splits = {name: (root / file).read_text().split() for name, file in SPLIT_FILES.items()}
    return root / IMAGES_DIR, captions, splits


def download_flickr8k(root):
    root = Path(root)
    if all((root / name).exists() for name in (IMAGES_DIR, CAPTIONS_FILE, *SPLIT_FILES.values())):
        return
    root.mkdir(parents=True, exist_ok=True)
    for name in ("Flickr8k_text.zip", "Flickr8k_Dataset.zip"):
        print(f"downloading {name}")
        urllib.request.urlretrieve(f"{BASE_URL}/{name}", root / name)
        with zipfile.ZipFile(root / name) as bundle:
            members = [item for item in bundle.namelist() if not item.startswith("__MACOSX/")]
            bundle.extractall(root, members)
        (root / name).unlink()


def open_image(path):
    return Image.open(path).convert("RGB")


class ClipEncoder:
    def __init__(self, name, device):
        self.processor = CLIPProcessor.from_pretrained(name)
        self.model = CLIPModel.from_pretrained(name).to(device).eval()
        self.device = device

    @torch.no_grad()
    def encode(self, images):
        pixels = self.processor(images=images, return_tensors="pt")["pixel_values"]
        output = self.model.get_image_features(pixel_values=pixels.to(self.device))
        # transformers < 5 returns the tensor, >= 5 wraps it in a model output.
        features = output if isinstance(output, torch.Tensor) else output.pooler_output
        return features.float().cpu()


def extract_features(encoder, encoder_name, images_dir, names, path, batch_size):
    if path.exists():
        return load_features(path)
    chunks = []
    for start in tqdm(range(0, len(names), batch_size), desc=f"CLIP features ({path.stem})"):
        images = [open_image(images_dir / name) for name in names[start : start + batch_size]]
        chunks.append(F.normalize(encoder.encode(images), dim=-1))
    cache = {"version": 1, "encoder_name": encoder_name, "normalized": True}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**cache, "names": names, "embeddings": torch.cat(chunks)}, path)
    return load_features(path)


def load_features(path):
    cache = torch.load(path, map_location="cpu", weights_only=True)
    return cache["names"], cache["embeddings"]


class CaptionDataset(Dataset):
    """One (embedding, padded tokens, length) example per (image, caption) pair."""

    def __init__(self, names, embeddings, captions, split_names, tokenizer, max_tokens):
        rows, eos = {name: row for row, name in enumerate(names)}, tokenizer.eos_token_id
        pairs = [(rows[name], caption) for name in split_names for caption in captions[name]]
        ids = [[*tokenizer.encode(caption)[: max_tokens - 1], eos] for _, caption in pairs]
        self.embeddings = embeddings
        self.rows, self.lengths = [row for row, _ in pairs], [len(sequence) for sequence in ids]
        width = max(self.lengths)
        self.tokens = torch.tensor([seq + [eos] * (width - len(seq)) for seq in ids])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.embeddings[self.rows[index]], self.tokens[index], self.lengths[index]
