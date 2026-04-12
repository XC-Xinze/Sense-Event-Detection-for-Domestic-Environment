import os
import sys
import json
import time
import torch
import torch.nn as nn
import numpy as np
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crnn import CRNN
from customDataloader import get_dataloader

# ===================== Configuration =====================
CONFIG = {
    # Data paths
    "train_feature_dir": "/mnt/data/3.datasets/0.Desed_synt/features_dual_128/audio/train/soundscapes",
    "train_tsv": "/mnt/data/3.datasets/0.Desed_synt/metadata/train/soundscapes.tsv",
    "val_feature_dir": "/mnt/data/3.datasets/0.Desed_synt/features_dual_128/audio/validation/soundscapes",
    "val_tsv": "/mnt/data/3.datasets/0.Desed_synt/metadata/validation/soundscapes.tsv",

    # Training parameters
    "batch_size": 32,
    "epochs": 100,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "num_workers": 4,

    # Model parameters
    "n_rnn_layers": 2,
    "rnn_hidden": 128,
    "dropout": 0.5,

    # Save directory
    "save_dir": "/mnt/data/2.logs/crnn_baseline",
}


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for feats, targets in loader:
        feats = feats.to(device)      # [B, 2, 128, 626]
        targets = targets.to(device)  # [B, 626, 10]

        preds = model(feats)          # [B, 626, 10]
        loss = criterion(preds, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * feats.size(0)

    return total_loss / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    for feats, targets in loader:
        feats = feats.to(device)
        targets = targets.to(device)

        preds = model(feats)
        loss = criterion(preds, targets)

        total_loss += loss.item() * feats.size(0)
        all_preds.append(preds.cpu())
        all_targets.append(targets.cpu())

    avg_loss = total_loss / len(loader.dataset)

    # Compute frame-level F1
    all_preds = torch.cat(all_preds)       # [N, 626, 10]
    all_targets = torch.cat(all_targets)
    binary_preds = (all_preds > 0.5).float()

    tp = (binary_preds * all_targets).sum(dim=(0, 1))
    fp = (binary_preds * (1 - all_targets)).sum(dim=(0, 1))
    fn = ((1 - binary_preds) * all_targets).sum(dim=(0, 1))

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1_per_class = 2 * precision * recall / (precision + recall + 1e-8)
    macro_f1 = f1_per_class.mean().item()

    return avg_loss, macro_f1, f1_per_class


def main():
    cfg = CONFIG
    os.makedirs(cfg["save_dir"], exist_ok=True)

    # Save config
    with open(os.path.join(cfg["save_dir"], "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Data loaders
    train_loader = get_dataloader(
        cfg["train_feature_dir"], cfg["train_tsv"],
        batch_size=cfg["batch_size"], shuffle=True,
        num_workers=cfg["num_workers"],
    )
    val_loader = get_dataloader(
        cfg["val_feature_dir"], cfg["val_tsv"],
        batch_size=cfg["batch_size"], shuffle=False,
        num_workers=cfg["num_workers"],
    )
    print(f"Train: {len(train_loader.dataset)} samples, Val: {len(val_loader.dataset)} samples")

    # Model
    model = CRNN(
        n_rnn_layers=cfg["n_rnn_layers"],
        rnn_hidden=cfg["rnn_hidden"],
        dropout=cfg["dropout"],
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {total_params:,}")

    criterion = nn.BCELoss()
    optimizer = Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=1e-6)

    # Training loop
    best_f1 = 0.0
    history = []

    classes = [
        'Alarm_bell_ringing', 'Blender', 'Cat', 'Dog', 'Dishes',
        'Electric_shaver_toothbrush', 'Frying', 'Running_water',
        'Speech', 'Vacuum_cleaner'
    ]

    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_f1, f1_per_class = validate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_f1": round(val_f1, 5),
            "lr": round(lr_now, 7),
            "time": round(elapsed, 1),
        }
        history.append(record)

        print(f"Epoch {epoch:3d}/{cfg['epochs']} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val F1: {val_f1:.4f} | "
              f"LR: {lr_now:.6f} | "
              f"{elapsed:.1f}s")

        # Save best model
        if val_f1 > best_f1:
            best_f1 = val_f1
            save_path = os.path.join(cfg["save_dir"], "best_model.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_f1": val_f1,
                "val_loss": val_loss,
            }, save_path)
            print(f"  >>> New best F1={val_f1:.4f}, saved.")
            for cls, f1 in zip(classes, f1_per_class):
                print(f"    {cls:<30s} F1={f1:.4f}")

        # Save history after each epoch
        with open(os.path.join(cfg["save_dir"], "history.json"), "w") as f:
            json.dump(history, f, indent=2)

    # Save last epoch model
    torch.save({
        "epoch": cfg["epochs"],
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }, os.path.join(cfg["save_dir"], "last_model.pt"))

    print(f"\nTraining done. Best Val F1: {best_f1:.4f}")
    print(f"Models saved to: {cfg['save_dir']}")


if __name__ == "__main__":
    main()
