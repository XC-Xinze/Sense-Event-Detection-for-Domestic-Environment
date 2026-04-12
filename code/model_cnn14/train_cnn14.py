import os
import sys
import json
import time
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "4.model"))

from cnn14_sed import CNN14_SED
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
    "num_workers": 4,

    # Differential learning rates: lower lr for pretrained layers, higher for new layers
    "lr_pretrained": 1e-4,
    "lr_new": 1e-3,
    "weight_decay": 1e-4,

    # Model parameters
    "n_rnn_layers": 2,
    "rnn_hidden": 128,
    "dropout": 0.5,

    # Pretrained weights path
    "pretrained_path": "/mnt/data/1.code/5.model_cnn14/Cnn14_mAP=0.431.pth",

    # Save directory
    "save_dir": "/mnt/data/2.logs/cnn14_baseline",
}


def build_optimizer(model, cfg):
    """Differential learning rate: lower for pretrained CNN, higher for new layers."""
    pretrained_params = []
    new_params = []

    pretrained_prefixes = ("conv_block1.", "conv_block2.", "conv_block3.", "conv_block4.")

    for name, param in model.named_parameters():
        if name.startswith(pretrained_prefixes):
            pretrained_params.append(param)
        else:
            new_params.append(param)

    optimizer = Adam([
        {"params": pretrained_params, "lr": cfg["lr_pretrained"]},
        {"params": new_params, "lr": cfg["lr_new"]},
    ], weight_decay=cfg["weight_decay"])

    return optimizer


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for feats, targets in loader:
        feats = feats.to(device)
        targets = targets.to(device)

        preds = model(feats)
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

    all_preds = torch.cat(all_preds)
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
    model = CNN14_SED(
        n_rnn_layers=cfg["n_rnn_layers"],
        rnn_hidden=cfg["rnn_hidden"],
        dropout=cfg["dropout"],
    )

    # Load pretrained weights
    if os.path.exists(cfg["pretrained_path"]):
        model.load_pretrained(cfg["pretrained_path"])
    else:
        print(f"WARNING: Pretrained weights not found at {cfg['pretrained_path']}")
        print("Training from scratch. Run download_weights.sh first.")

    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {total_params:,}")

    criterion = nn.BCELoss()
    optimizer = build_optimizer(model, cfg)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=1e-6)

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
        lr_pre = optimizer.param_groups[0]["lr"]
        lr_new = optimizer.param_groups[1]["lr"]

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_f1": round(val_f1, 5),
            "lr_pretrained": round(lr_pre, 7),
            "lr_new": round(lr_new, 7),
            "time": round(elapsed, 1),
        }
        history.append(record)

        print(f"Epoch {epoch:3d}/{cfg['epochs']} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val F1: {val_f1:.4f} | "
              f"LR(pre/new): {lr_pre:.6f}/{lr_new:.6f} | "
              f"{elapsed:.1f}s")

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

        with open(os.path.join(cfg["save_dir"], "history.json"), "w") as f:
            json.dump(history, f, indent=2)

    torch.save({
        "epoch": cfg["epochs"],
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }, os.path.join(cfg["save_dir"], "last_model.pt"))

    print(f"\nTraining done. Best Val F1: {best_f1:.4f}")
    print(f"Models saved to: {cfg['save_dir']}")


if __name__ == "__main__":
    main()
