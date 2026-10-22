"""Multitask training: sound event tagging (multi-label) + acoustic scene
classification (multi-class) on 5-second chunks.

    loss = a * BCE(events) + (1 - a) * CE(scenes)

Example:
    python -m src.train --model PANNs --architecture sequential \
        --data_path /path/to/audio --checkpoint pretrained/Cnn14_16k_mAP=0.438.pth
"""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .dataset import WavDataset
from .labels import EVENT_COLUMNS, SCENE_COLUMNS
from .models import NATIVE_SAMPLE_RATES, build_model
from .models.factory import MODELS
from .scheduler import get_cosine_schedule_with_warmup


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # Model
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--architecture", choices=["sequential", "multihead"], required=True)
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Pretrained checkpoint (PANNs/BEATs). PaSST downloads its own weights.")

    # Data
    p.add_argument("--data_path", type=str, required=True, help="Root folder of the audio chunks.")
    p.add_argument("--train_csv", type=str, default="labels/development_25_chunk.csv")
    p.add_argument("--eval_csv", type=str, default="labels/evaluation_25_chunk.csv")
    p.add_argument("--sample_rate", type=int, default=44100,
                   help="Loading sample rate. 0 = native rate of the model "
                        f"{NATIVE_SAMPLE_RATES}. Default 44100 reproduces the original experiments.")
    p.add_argument("--num_workers", type=int, default=4)

    # Output
    p.add_argument("--output_dir", type=str, default="results",
                   help="Results go to <output_dir>/<model>_<architecture>/a_<a>/")
    p.add_argument("--save_model", action="store_true", help="Save the final weights.")

    # Training
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--lr_backbone", type=float, default=1e-5)
    p.add_argument("--lr_heads", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--a", type=float, default=0.8, help="Weight of the event loss (scene loss weight = 1 - a).")
    p.add_argument("--warmup_steps", type=int, default=2000, help="Scheduler warm-up, in epochs.")
    p.add_argument("--schedule_steps", type=int, default=200, help="Scheduler total length, in epochs.")
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion_at, criterion_asc, a, device, optimizer=None):
    """One pass over `loader`. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)

    losses = {"sound": [], "scene": [], "total": []}
    filenames, event_logits_all, scene_logits_all = [], [], []

    with torch.set_grad_enabled(training):
        for batch in loader:
            waveform = batch["waveform"].to(device)              # [B, samples]
            scene_label = batch["scene_label"].to(device).long()  # [B]
            event_label = batch["event_label"].to(device).float() # [B, 25]

            event_logits, scene_logits = model(waveform)

            loss_sound = criterion_at(event_logits, event_label)
            loss_scene = criterion_asc(scene_logits, scene_label)
            loss = a * loss_sound + (1 - a) * loss_scene

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            losses["sound"].append(loss_sound.item())
            losses["scene"].append(loss_scene.item())
            losses["total"].append(loss.item())
            filenames.extend(batch["chunk_name"])
            event_logits_all.append(event_logits.detach().cpu().numpy())
            scene_logits_all.append(scene_logits.detach().cpu().numpy())

    mean_losses = {k: float(np.mean(v)) for k, v in losses.items()}
    return mean_losses, filenames, np.concatenate(event_logits_all), np.concatenate(scene_logits_all)


def save_logits(out_dir, split, epoch, filenames, event_logits, scene_logits):
    df_event = pd.DataFrame(event_logits, columns=EVENT_COLUMNS)
    df_scene = pd.DataFrame(scene_logits, columns=SCENE_COLUMNS)
    df_event.insert(0, "filename", filenames)
    df_scene.insert(0, "filename", filenames)
    df_event.to_csv(out_dir / "event" / split / f"epoch_{epoch}.csv", index=False)
    df_scene.to_csv(out_dir / "scene" / split / f"epoch_{epoch}.csv", index=False)


def main():
    args = parse_args()
    if args.seed is not None:
        set_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Output folders
    a_str = str(args.a).replace(".", "")
    out_dir = Path(args.output_dir) / f"{args.model}_{args.architecture}" / f"a_{a_str}"
    for task in ("event", "scene"):
        for split in ("train", "test"):
            (out_dir / task / split).mkdir(parents=True, exist_ok=True)

    # Data
    sr = args.sample_rate or NATIVE_SAMPLE_RATES[args.model]
    train_ds = WavDataset(pd.read_csv(args.train_csv), args.data_path, sr)
    eval_ds = WavDataset(pd.read_csv(args.eval_csv), args.data_path, sr)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    eval_loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    # Model, losses, optimizer
    model, backbone_params, head_params = build_model(args.model, args.architecture, args.checkpoint)
    model = model.to(device)

    criterion_at = nn.BCEWithLogitsLoss()    # events: multi-label
    criterion_asc = nn.CrossEntropyLoss()    # scenes: multi-class

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr_backbone},
        {"params": head_params, "lr": args.lr_heads},
    ], weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, args.schedule_steps)

    print(f"Model: {args.model} ({args.architecture}) | device: {device} | sample rate: {sr} Hz")
    print(f"Results: {out_dir}")

    history = []
    start = time.time()
    for epoch in range(args.epochs):
        epoch_start = time.time()

        train_loss, *train_out = run_epoch(model, train_loader, criterion_at, criterion_asc, args.a, device, optimizer)
        scheduler.step()
        save_logits(out_dir, "train", epoch, *train_out)

        test_loss, *test_out = run_epoch(model, eval_loader, criterion_at, criterion_asc, args.a, device)
        save_logits(out_dir, "test", epoch, *test_out)

        history.append({
            "loss_sound_train": train_loss["sound"], "loss_scene_train": train_loss["scene"],
            "loss_total_train": train_loss["total"], "loss_sound_test": test_loss["sound"],
            "loss_scene_test": test_loss["scene"], "loss_total_test": test_loss["total"],
        })
        pd.DataFrame(history).to_csv(out_dir / "loss_history.csv", index=False)

        elapsed = time.time() - start
        remaining = elapsed / (epoch + 1) * (args.epochs - epoch - 1)
        print(f"Epoch {epoch + 1}/{args.epochs} in {time.time() - epoch_start:.1f} s | "
              f"train {train_loss['total']:.4f} | test {test_loss['total']:.4f} | "
              f"ETA {remaining / 60:.1f} min")

    if args.save_model:
        torch.save(model.state_dict(), out_dir / "model_final.pt")


if __name__ == "__main__":
    main()
