"""Command line: clipcap <command> --config <file.yaml>."""

import argparse
from pathlib import Path

import torch
import yaml

from clipcap import data, evaluation
from clipcap.data import ClipEncoder
from clipcap.generation import generate
from clipcap.model import build_model, load_gpt2, load_tokenizer, load_weights
from clipcap.train import seed_everything, train

# The YAML files only list what differs from these values.
DEFAULTS = yaml.safe_load("""
data: {root: data/flickr8k, features_dir: data/features/clip-vit-base-patch32,
  max_caption_tokens: 40, num_workers: 4}
model: {clip_name: openai/clip-vit-base-patch32, gpt2_name: gpt2, mapper_type: mlp,
  prefix_length: 10, freeze_gpt2: true, mapper_hidden_ratio: 0.5, mapper_num_layers: 8,
  mapper_num_heads: 8, mapper_dropout: 0.0}
training: {output_dir: outputs/default, epochs: 20, batch_size: 40, learning_rate: 1.0e-4,
  weight_decay: 0.0, warmup_steps: 500, max_grad_norm: 1.0, patience: 3, seed: 42,
  device: auto, mixed_precision: true}
generation: {strategy: greedy, max_new_tokens: 30, beam_size: 5, length_penalty: 1.0,
  top_p: 0.9, temperature: 1.0}
""")


def load_config(path):
    cfg = {section: dict(values) for section, values in DEFAULTS.items()}
    for section, values in yaml.safe_load(Path(path).read_text(encoding="utf-8")).items():
        if unknown := set(values) - set(cfg.get(section, {})):
            raise ValueError(f"{path}: unknown keys in section '{section}': {sorted(unknown)}")
        cfg[section].update(values)
    return cfg


def get_device(cfg):
    name = cfg["training"]["device"]
    return torch.device(name if name != "auto" else "cuda" if torch.cuda.is_available() else "cpu")


def load_split(cfg, split):
    _, captions, splits = data.load_flickr8k(cfg["data"]["root"])
    cache = data.load_features(Path(cfg["data"]["features_dir"], f"{split}.pt"))
    return *cache, captions, splits[split]


def trained_model(cfg, clip_dim, checkpoint):
    model = build_model(cfg["model"], clip_dim, load_gpt2(cfg["model"]["gpt2_name"]))
    load_weights(model, checkpoint or Path(cfg["training"]["output_dir"], "best.pt"))
    return model.to(get_device(cfg)).eval()


def run_extract(args, cfg):
    images_dir, _, splits = data.load_flickr8k(cfg["data"]["root"])
    name = cfg["model"]["clip_name"]
    encoder = ClipEncoder(name, get_device(cfg))
    for split, images in splits.items():
        path = Path(cfg["data"]["features_dir"], f"{split}.pt")
        data.extract_features(encoder, name, images_dir, images, path, args.batch_size)


def run_train(args, cfg):
    # The order of the random operations (seed, GPT-2, mapper, epochs) fixes the results.
    seed_everything(cfg["training"]["seed"])
    options = (load_tokenizer(cfg["model"]["gpt2_name"]), cfg["data"]["max_caption_tokens"])
    sets = [data.CaptionDataset(*load_split(cfg, split), *options) for split in ("train", "val")]
    gpt2 = load_gpt2(cfg["model"]["gpt2_name"])
    model = build_model(cfg["model"], sets[0].embeddings.shape[1], gpt2)
    output_dir = Path(cfg["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    train(model, *sets, cfg, get_device(cfg))


def run_evaluate(args, cfg):
    inputs = load_split(cfg, args.split)
    tokenizer = load_tokenizer(cfg["model"]["gpt2_name"])
    model = trained_model(cfg, inputs[1].shape[1], args.checkpoint)
    report = evaluation.evaluate(model, tokenizer, *inputs, cfg, args.split, args.meteor)
    evaluation.write_json(args.output or evaluation.report_path(cfg, args.split), report)
    print({name: round(100 * value, 2) for name, value in report["scores"].items()})


def run_caption(args, cfg):
    encoder = ClipEncoder(cfg["model"]["clip_name"], get_device(cfg))
    # The model was trained on L2-normalised embeddings.
    images = [data.open_image(path) for path in args.images]
    embeddings = torch.nn.functional.normalize(encoder.encode(images), dim=-1).to(get_device(cfg))
    tokenizer = load_tokenizer(cfg["model"]["gpt2_name"])
    model = trained_model(cfg, embeddings.shape[1], args.checkpoint)
    generator = torch.Generator().manual_seed(cfg["training"]["seed"])
    captions = generate(model, embeddings, cfg["generation"], tokenizer.eos_token_id, generator)
    for path, ids in zip(args.images, captions, strict=True):
        print(f"{path}\t{tokenizer.decode(ids).strip()}")


def run_export(args, cfg):
    target, record = (args.name, args.split, args.predictions_dir, args.runs_dir), {}
    if args.scores:
        clip_dim = load_split(cfg, args.split)[1].shape[1]
        model = build_model(cfg["model"], clip_dim, load_gpt2(cfg["model"]["gpt2_name"]))
        history = Path(cfg["training"]["output_dir"], "history.json")
        history = evaluation.read_json(history) if history.exists() else None
        record = {"metrics": evaluation.read_json(args.scores), "model": model, "config": cfg}
        record |= {"history": history, "time_min": args.time_min, "gpu_peak_mb": args.gpu_peak_mb}
    evaluation.export_team(evaluation.report_path(cfg, args.split), *target, **record)


def run_figures(args, cfg):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.runs:
        evaluation.plot_training_curves(args.runs, args.output_dir / "training_curves.png")
    for kind in ("best", "worst") if args.report else ():
        output = args.output_dir / f"captions_{kind}.png"
        evaluation.plot_examples(args.report, args.images_dir, output, kind, args.count)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="clipcap", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    names = ("download", "extract", "train", "evaluate", "caption", "export", "report", "figures")
    add = {name: commands.add_parser(name).add_argument for name in names}
    for name in names[:6]:
        add[name]("--config", required=True, help="experiment YAML file")
    for name in ("evaluate", "export"):
        add[name]("--split", choices=("train", "val", "test"), default="test")
    for name in ("evaluate", "caption"):
        add[name]("--checkpoint", help="default: best.pt in the output directory")
    for name in ("evaluate", "caption", "export"):
        group = commands.choices[name].add_mutually_exclusive_group()
        group.add_argument("--strategy", choices=("greedy", "beam", "nucleus"))
        group.add_argument("--beam-search", type=int, metavar="K", help="beam search of width K")
    add["extract"]("--batch-size", type=int, default=64)
    add["evaluate"]("--output", type=Path, help="report file (default: in the output directory)")
    add["evaluate"]("--meteor", action="store_true", help="also compute METEOR (needs Java)")
    add["caption"]("images", nargs="+")
    add["export"]("--name", required=True, help="run name in the team's comparison")
    add["export"]("--predictions-dir", default="f8k/results/clipcap/preds")
    add["export"]("--runs-dir", default="f8k/results/runs")
    add["export"]("--scores", help="JSON written by 'evaluate.py --out'")
    add["export"]("--time-min", type=float)
    add["export"]("--gpu-peak-mb", type=int)
    add["report"]("reports", nargs="+")
    add["figures"]("--output-dir", type=Path, required=True)
    add["figures"]("--runs", nargs="*", help="run directories")
    add["figures"]("--report", help="evaluation report to illustrate")
    add["figures"]("--images-dir")
    add["figures"]("--count", type=int, default=6)
    args = parser.parse_args(argv)
    cfg = load_config(args.config) if "config" in args else None
    if getattr(args, "strategy", None):
        cfg["generation"]["strategy"] = args.strategy
    if getattr(args, "beam_search", None):
        cfg["generation"].update(strategy="beam", beam_size=args.beam_search)
    if args.command == "download":
        data.download_flickr8k(cfg["data"]["root"])
    elif args.command == "report":
        print(evaluation.results_table(args.reports))
    else:
        globals()[f"run_{args.command}"](args, cfg)
    return 0
