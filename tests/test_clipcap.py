"""Offline tests: a tiny GPT-2 and a fake CLIP stand in for the pretrained models."""

import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from transformers import GPT2Config, GPT2LMHeadModel

from clipcap.cli import DEFAULTS, load_config, main
from clipcap.evaluation import compute_metrics, tokenize_for_scoring
from clipcap.generation import beam_search, greedy_decode, nucleus_sample
from clipcap.model import build_model, load_weights

torch.set_num_threads(1)
MLP_KEYS = "mapper.network.0.weight mapper.network.3.weight"
TRANSFORMER_KEYS = "mapper.project.weight mapper.queries mapper.encoder.layers.0.linear1.weight"
COMMON = {"batch_size": 40, "warmup_steps": 500, "patience": 3, "seed": 42, "strategy": "greedy"}
COMMON |= {"beam_size": 5, "max_new_tokens": 30, "max_caption_tokens": 40}
COMMON |= {"features_dir": "data/features/clip-vit-base-patch32"}
EXPERIMENTS = [
    ("mlp_frozen", "mlp", True, 10, 20, 1e-4),
    ("transformer_frozen", "transformer", True, 10, 20, 1e-4),
    ("mlp_finetune", "mlp", False, 10, 10, 2e-5),
    *((f"ablations/prefix_{n}", "mlp", True, n, 20, 1e-4) for n in (5, 20, 40)),
]


class WordTokenizer:
    def __init__(self):
        self.words, self.eos_token_id = ["<eos>"], 0

    def encode(self, text):
        self.words += [word for word in dict.fromkeys(text.split()) if word not in self.words]
        return [self.words.index(word) for word in text.split()]

    def decode(self, ids):
        return " ".join(self.words[i] if i < len(self.words) else "?" for i in ids)


class ColourEncoder:
    def encode(self, images):
        pixels = [image.resize((1, 1)).getpixel((0, 0)) for image in images]
        return torch.tensor([[r, g, b, r + g, g + b, 255.0] for r, g, b in pixels]) / 255


def tiny_gpt2(name=None):
    sizes = {"vocab_size": 40, "n_positions": 32, "n_embd": 16, "n_layer": 2, "n_head": 2}
    return GPT2LMHeadModel(GPT2Config(**sizes, bos_token_id=0, eos_token_id=0))


def tiny_model(seed=0, **options):
    torch.manual_seed(seed)
    small = {"prefix_length": 3, "mapper_num_layers": 1, "mapper_num_heads": 2}
    return build_model({**DEFAULTS["model"], **small, **options}, 8, tiny_gpt2()).eval()


def tiny_flickr8k(root):
    (root / "Flicker8k_Dataset").mkdir(parents=True)
    lines = []
    for split, count in (("train", 4), ("dev", 2), ("test", 2)):
        names = [f"{split}_{i}.jpg" for i in range(count)]
        (root / f"Flickr_8k.{split}Images.txt").write_text("\n".join(names) + "\n")
        for i, name in enumerate(names):
            Image.new("RGB", (32, 24), (60 * i, 200, 30)).save(root / "Flicker8k_Dataset" / name)
            subject = ("dog", "cat", "child", "man")[i]
            lines += [f"{name}#{n}\tA {subject} is playing outside , take {n} ." for n in range(5)]
    (root / "Flickr8k.token.txt").write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize(("mapper", "keys"), [("mlp", MLP_KEYS), ("transformer", TRANSFORMER_KEYS)])
def test_shapes_and_checkpoint_keys(mapper, keys):
    model = tiny_model(mapper_type=mapper)
    assert model.mapper(torch.randn(5, 8)).shape == (5, 3, 16)
    assert {*keys.split(), "gpt2.transformer.wte.weight"} <= set(model.state_dict())
    assert all(key.startswith("mapper.") for key in model.checkpoint_state())
    assert not model.train().gpt2.training  # frozen: no dropout


def test_padding_does_not_change_the_loss():
    model, embeddings = tiny_model(), torch.randn(2, 8)
    tokens, mask = torch.randint(1, 40, (2, 6)), torch.ones(2, 6, dtype=torch.bool)
    loss, logits = model(embeddings, tokens, mask)
    assert loss.isfinite() and logits.shape == (2, 6, 40)
    padding = torch.zeros(2, 3, dtype=torch.long)
    padded = torch.cat([tokens, padding], 1), torch.cat([mask, padding.bool()], 1)
    assert model(embeddings, *padded)[0].item() == pytest.approx(loss.item(), abs=1e-5)


@pytest.mark.parametrize("frozen", [True, False])
def test_historical_checkpoint(tmp_path, frozen):
    source, target = (tiny_model(seed, freeze_gpt2=frozen) for seed in (0, 1))
    state = source.checkpoint_state()
    torch.save({"version": 1, "model": state, "optimizer": {}, "state": {}}, tmp_path / "a.pt")
    load_weights(target, tmp_path / "a.pt")
    assert all(torch.equal(target.state_dict()[key], value) for key, value in state.items())
    torch.save({"version": 1, "model": {}}, tmp_path / "b.pt")
    with pytest.raises(ValueError, match="does not match"):
        load_weights(target, tmp_path / "b.pt")


@pytest.mark.parametrize("seed", range(5))
def test_decoding(seed):
    model, embeddings = tiny_model(seed), torch.randn(4, 8)
    eos = greedy_decode(model, embeddings, -1, 8)[0][3]  # a token that does get generated
    greedy = greedy_decode(model, embeddings, eos, 8)
    assert beam_search(model, embeddings, eos, 8, beam_size=1) == greedy
    assert nucleus_sample(model, embeddings, eos, 8, 1e-6, 1.0, None) == greedy
    beams = beam_search(model, embeddings, eos, 8, beam_size=3)
    sampled = nucleus_sample(model, embeddings, eos, 8, 0.9, 1.0, None)
    assert all(eos not in ids and len(ids) <= 8 for ids in greedy + beams + sampled)


def test_metrics():
    assert tokenize_for_scoring("A dog, running!") == "a dog running"
    references = {"a": ["A dog runs on the grass", "A dog"], "b": ["Two men play football", "Men"]}
    scores = compute_metrics(references, {image: refs[0] for image, refs in references.items()})
    assert list(scores) == ["bleu1", "bleu2", "bleu3", "bleu4", "rouge_l", "cider"]
    assert scores["bleu4"] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize(("name", "mapper", "frozen", "prefix", "epochs", "rate"), EXPERIMENTS)
def test_experiment_configs(tmp_path, name, mapper, frozen, prefix, epochs, rate):
    cfg = load_config(Path(__file__).parents[1] / "configs" / f"{name}.yaml")
    expected = COMMON | {"mapper_type": mapper, "freeze_gpt2": frozen, "prefix_length": prefix}
    expected |= {"output_dir": f"outputs/{name}", "epochs": epochs, "learning_rate": rate}
    values = {key: value for section in cfg.values() for key, value in section.items()}
    assert expected.items() <= values.items()
    (tmp_path / "bad.yaml").write_text("training: {epoch: 3}")
    with pytest.raises(ValueError, match="epoch"):
        load_config(tmp_path / "bad.yaml")


def test_command_line(tmp_path, monkeypatch, capsys):
    tokenizer = WordTokenizer()
    monkeypatch.setattr("clipcap.cli.load_gpt2", tiny_gpt2)
    monkeypatch.setattr("clipcap.cli.load_tokenizer", lambda name: tokenizer)
    monkeypatch.setattr("clipcap.cli.ClipEncoder", lambda name, device: ColourEncoder())
    root, run, config = tmp_path / "flickr8k", tmp_path / "run", tmp_path / "config.yaml"
    tiny_flickr8k(root)
    config.write_text(f"""
data: {{root: {root}, features_dir: {tmp_path}/features, num_workers: 0}}
model: {{prefix_length: 3, freeze_gpt2: false}}
training: {{output_dir: {run}, epochs: 2, batch_size: 8, learning_rate: 5.0e-3, warmup_steps: 1,
  device: cpu}}
generation: {{max_new_tokens: 10}}
""")

    def clipcap(command, *options):
        with_config = () if command in ("report", "figures") else ("--config", config)
        assert main([command, *map(str, (*with_config, *options))]) == 0
        return capsys.readouterr().out

    clipcap("extract")
    clipcap("train")
    history = json.loads((run / "history.json").read_text())
    keys = {"epoch", "train_loss", "val_loss", "learning_rate", "val_perplexity"}
    assert [set(entry) for entry in history] == [keys, keys]
    assert (run / "best.pt").exists() and load_config(run / "config.yaml") == load_config(config)
    beam, image = run / "eval_test_beam.json", root / "Flicker8k_Dataset" / "test_0.jpg"
    clipcap("evaluate", "--split", "test", "--beam-search", 2, "--output", beam)
    report = json.loads(beam.read_text())
    assert set(report) == {"split", "num_images", "scores", "generation", "captions"}
    assert (report["generation"]["strategy"], report["generation"]["beam_size"]) == ("beam", 2)
    assert [set(item) for item in report["captions"]] == [{"image", "caption", "references"}] * 2
    clipcap("evaluate", "--strategy", "greedy")
    assert "beam (2)" in clipcap("report", beam, run / "eval_test_greedy.json")
    (tmp_path / "scores.json").write_text('{"CIDEr": 0.5}')
    folders = ("--predictions-dir", tmp_path / "preds", "--runs-dir", tmp_path / "runs")
    clipcap("export", "--beam-search=2", "--name=T", *folders, "--scores", tmp_path / "scores.json")
    predictions = json.loads((tmp_path / "preds" / "preds_T_test.json").read_text())
    assert predictions == {item["image"]: item["caption"] for item in report["captions"]}
    (record,) = (tmp_path / "runs").glob("T_*.json")
    fields = "config date git_commit gpu_peak_mb history metrics name params_total params_trainable"
    assert " ".join(sorted(json.loads(record.read_text()))) == f"{fields} status time_min"
    assert clipcap("caption", "--beam-search", 2, image) == f"{image}\t{predictions[image.name]}\n"
    options = ("--runs", run, "--report", beam, "--images-dir", image.parent)
    clipcap("figures", "--output-dir", tmp_path, *options)
    assert len(list(tmp_path.glob("*.png"))) == 3
