"""
Compare ALL experiments including PCEN.
Saves figures to figures_all/.

Usage:
    python compare_all.py
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

LOGS_ROOT = "/mnt/data/2.logs"
OUTPUT_DIR = "/mnt/data/1.code/6.evaluation/figures_all"

# All experiments (dir_name -> display_name)
EXPERIMENTS = {
    "crnn_baseline":    "CRNN (dual)",
    "crnn_mel":         "CRNN (mel)",
    "crnn_greenwood":   "CRNN (greenwood)",
    "crnn_pcen":        "CRNN (PCEN)",
    "cnn14_baseline":   "CNN14 (dual)",
    "cnn14_mel":        "CNN14 (mel)",
    "cnn14_greenwood":  "CNN14 (greenwood)",
    "cnn14_pcen":       "CNN14 (PCEN)",
}

# Color scheme: CRNN blues, CNN14 reds, PCEN green
COLORS = {
    "CRNN (dual)":      "#2196F3",
    "CRNN (mel)":       "#64B5F6",
    "CRNN (greenwood)": "#BBDEFB",
    "CRNN (PCEN)":      "#4CAF50",
    "CNN14 (dual)":     "#FF5722",
    "CNN14 (mel)":      "#FF8A65",
    "CNN14 (greenwood)":"#FFCCBC",
    "CNN14 (PCEN)":     "#8BC34A",
}


def load_history(log_dir):
    path = os.path.join(log_dir, "history.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def discover_experiments():
    names, histories, dirs = [], [], []
    for dir_name, display_name in EXPERIMENTS.items():
        log_dir = os.path.join(LOGS_ROOT, dir_name)
        hist = load_history(log_dir)
        if hist is not None:
            names.append(display_name)
            histories.append(hist)
            dirs.append(dir_name)
    return names, histories, dirs


def print_summary_table(names, histories, dirs):
    print("\n" + "=" * 80)
    print(f"{'Experiment':<25s} {'Dir':<20s} {'Best F1':>8s} {'Epoch':>6s} {'Val Loss':>9s}")
    print("-" * 80)
    for name, hist, d in zip(names, histories, dirs):
        f1s = [r["val_f1"] for r in hist]
        best_idx = np.argmax(f1s)
        r = hist[best_idx]
        print(f"{name:<25s} {d:<20s} {r['val_f1']:>8.4f} {r['epoch']:>6d} {r['val_loss']:>9.5f}")
    print("=" * 80)


def plot_f1_curves(names, histories, output_dir):
    fig, ax = plt.subplots(figsize=(13, 6))
    for name, hist in zip(names, histories):
        epochs = [r["epoch"] for r in hist]
        f1s = [r["val_f1"] for r in hist]
        color = COLORS.get(name, "#999999")
        lw = 2.5 if "PCEN" in name else 1.5
        ax.plot(epochs, f1s, label=name, color=color, linewidth=lw)
        best_idx = np.argmax(f1s)
        ax.scatter(epochs[best_idx], f1s[best_idx], color=color,
                   s=80 if "PCEN" in name else 50, zorder=5,
                   edgecolors="black", linewidth=0.8)

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Validation Macro F1", fontsize=12)
    ax.set_title("Validation F1 — All Experiments (incl. PCEN)", fontsize=14)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, "all_f1_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_best_f1_bar(names, histories, output_dir):
    all_names = []
    all_f1s = []
    colors = []
    for name, hist in zip(names, histories):
        f1s = [r["val_f1"] for r in hist]
        all_names.append(name)
        all_f1s.append(max(f1s))
        colors.append(COLORS.get(name, "#999999"))

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(all_names))
    bars = ax.bar(x, all_f1s, color=colors, width=0.6, edgecolor="black", linewidth=0.8)

    for bar, f1 in zip(bars, all_f1s):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{f1:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(all_names, fontsize=9, rotation=15, ha="right")
    ax.set_ylabel("Best Validation Macro F1", fontsize=12)
    ax.set_title("Feature Comparison — Best F1 (incl. PCEN)", fontsize=14)
    ax.set_ylim(0, max(all_f1s) * 1.15)
    ax.grid(True, alpha=0.3, axis="y")

    legend_elements = [
        Patch(facecolor='#2196F3', edgecolor='black', label='CRNN'),
        Patch(facecolor='#FF5722', edgecolor='black', label='CNN14'),
        Patch(facecolor='#4CAF50', edgecolor='black', label='PCEN (new)'),
    ]
    ax.legend(handles=legend_elements, fontsize=11)
    plt.tight_layout()
    path = os.path.join(output_dir, "all_best_f1.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_loss_curves(names, histories, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name, hist in zip(names, histories):
        epochs = [r["epoch"] for r in hist]
        color = COLORS.get(name, "#999999")
        lw = 2.5 if "PCEN" in name else 1.5
        axes[0].plot(epochs, [r["train_loss"] for r in hist],
                     label=name, color=color, linewidth=lw)
        axes[1].plot(epochs, [r["val_loss"] for r in hist],
                     label=name, color=color, linewidth=lw)

    axes[0].set_title("Training Loss", fontsize=13)
    axes[1].set_title("Validation Loss", fontsize=13)
    for ax in axes:
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel("Loss", fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, "all_loss_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_real_eval_comparison(output_dir):
    """Compare synthetic validation vs real evaluation results."""
    results_dir = "/mnt/data/1.code/6.evaluation/results_real"
    if not os.path.exists(results_dir):
        print("No real eval results found, skipping.")
        return

    # Load real evaluation results
    real_results = {}
    for f in os.listdir(results_dir):
        if f.endswith(".json"):
            with open(os.path.join(results_dir, f)) as fh:
                d = json.load(fh)
                key = f"{d['model']}_{d['channels']}"
                real_results[key] = d

    # Load validation best F1
    val_results = {}
    for dir_name, display_name in EXPERIMENTS.items():
        hist = load_history(os.path.join(LOGS_ROOT, dir_name))
        if hist:
            best_f1 = max(r["val_f1"] for r in hist)
            val_results[dir_name] = best_f1

    # Mapping: dir_name -> real result key
    mapping = {
        "crnn_baseline": "crnn_dual",
        "crnn_mel": "crnn_mel",
        "crnn_greenwood": "crnn_greenwood",
        "crnn_pcen": "crnn_pcen",
        "cnn14_baseline": "cnn14_dual",
        "cnn14_mel": "cnn14_mel",
        "cnn14_greenwood": "cnn14_greenwood",
        "cnn14_pcen": "cnn14_pcen",
    }

    matched_names = []
    val_f1s = []
    real_event_f1s = []
    real_seg_f1s = []

    for dir_name, real_key in mapping.items():
        if dir_name in val_results and real_key in real_results:
            matched_names.append(EXPERIMENTS[dir_name])
            val_f1s.append(val_results[dir_name])
            real_event_f1s.append(real_results[real_key]["event_based"]["f1"])
            real_seg_f1s.append(real_results[real_key]["segment_based"]["f1"])

    if not matched_names:
        return

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(matched_names))
    w = 0.25

    ax.bar(x - w, val_f1s, w, label="Val F1 (synthetic)", color="#2196F3", edgecolor="black", linewidth=0.5)
    ax.bar(x, real_seg_f1s, w, label="Segment F1 (real)", color="#FF9800", edgecolor="black", linewidth=0.5)
    ax.bar(x + w, real_event_f1s, w, label="Event F1 (real)", color="#F44336", edgecolor="black", linewidth=0.5)

    for i in range(len(matched_names)):
        ax.text(x[i] - w, val_f1s[i] + 0.01, f"{val_f1s[i]:.3f}", ha="center", fontsize=8)
        ax.text(x[i], real_seg_f1s[i] + 0.01, f"{real_seg_f1s[i]:.3f}", ha="center", fontsize=8)
        ax.text(x[i] + w, real_event_f1s[i] + 0.01, f"{real_event_f1s[i]:.3f}", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(matched_names, fontsize=9)
    ax.set_ylabel("F1 Score", fontsize=12)
    ax.set_title("Synthetic Validation vs Real Evaluation", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    path = os.path.join(output_dir, "synthetic_vs_real.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    names, histories, dirs = discover_experiments()

    if not names:
        print("No experiments found.")
        return

    print(f"Found {len(names)} experiments.")
    print_summary_table(names, histories, dirs)

    plot_f1_curves(names, histories, OUTPUT_DIR)
    plot_best_f1_bar(names, histories, OUTPUT_DIR)
    plot_loss_curves(names, histories, OUTPUT_DIR)
    plot_real_eval_comparison(OUTPUT_DIR)

    print(f"\nAll figures saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
