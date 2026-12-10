"""Training loop: AdamW, warm-up then linear decay, mixed precision, early stopping."""

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def linear_warmup_decay(step, warmup_steps, total_steps):
    if step < warmup_steps:
        return (step + 1) / (warmup_steps + 1)
    return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))


def train(model, train_set, val_set, cfg, device):
    options, workers = cfg["training"], cfg["data"]["num_workers"]
    output_dir = Path(options["output_dir"])
    train_loader = DataLoader(train_set, options["batch_size"], shuffle=True, num_workers=workers)
    val_loader = DataLoader(val_set, options["batch_size"], shuffle=False, num_workers=workers)
    model.to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    rate, decay = options["learning_rate"], options["weight_decay"]
    optimizer = torch.optim.AdamW(parameters, lr=rate, weight_decay=decay)
    warmup, total_steps = options["warmup_steps"], options["epochs"] * len(train_loader)
    scheduler = LambdaLR(optimizer, lambda step: linear_warmup_decay(step, warmup, total_steps))
    use_amp = options["mixed_precision"] and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    def run_epoch(loader, training):
        model.train(training)
        total, count = 0.0, 0
        for embeddings, tokens, lengths in loader:
            tokens = tokens[:, : lengths.max()]
            mask = torch.arange(tokens.shape[1]) < lengths.unsqueeze(1)
            with torch.autocast(device.type, enabled=use_amp):
                loss, _ = model(embeddings.to(device), tokens.to(device), mask.to(device))
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, options["max_grad_norm"])
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
            total += loss.item() * int(lengths.sum())
            count += int(lengths.sum())
        return total / count

    history, best_epoch, best_loss = [], 0, math.inf
    for epoch in range(1, options["epochs"] + 1):
        seed_everything(options["seed"] + epoch)
        train_loss = run_epoch(train_loader, True)
        with torch.no_grad():
            val_loss = run_epoch(val_loader, False)
        entry = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        entry |= {"learning_rate": scheduler.get_last_lr()[0], "val_perplexity": math.exp(val_loss)}
        history.append(entry)
        (output_dir / "history.json").write_text(json.dumps(history, indent=2))
        print(f"epoch {epoch}/{options['epochs']} | train {train_loss:.4f} | val {val_loss:.4f}")
        if val_loss < best_loss:
            best_epoch, best_loss = epoch, val_loss
            checkpoint = {"version": 1, "model": model.checkpoint_state(), "epoch": epoch}
            torch.save({**checkpoint, "val_loss": val_loss}, output_dir / "best.pt")
        elif 0 < options["patience"] <= epoch - best_epoch:
            break  # early stopping
    return history
