"""
Median filter post-processing for SED.
1) Tune per-class window sizes on validation set
2) Evaluate on real eval set with tuned windows

Usage:
    python median_filter_eval.py --model cnn14 --channels mel \
        --checkpoint /mnt/data/2.logs/cnn14_mel/best_model.pt
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import median_filter
import sed_eval
import dcase_util

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "4.model"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "5.model_cnn14"))

CLASSES = [
    'Alarm_bell_ringing', 'Blender', 'Cat', 'Dog', 'Dishes',
    'Electric_shaver_toothbrush', 'Frying', 'Running_water',
    'Speech', 'Vacuum_cleaner'
]

SR = 16000
HOP = 256
N_FRAMES = 626
CLIP_DURATION = 10.0

# Candidate window sizes (in frames, odd numbers)
# 7 frames ~ 0.11s, 15 ~ 0.24s, 31 ~ 0.50s, 51 ~ 0.82s, 71 ~ 1.14s
CANDIDATE_WINDOWS = [1, 7, 11, 15, 21, 31, 41, 51, 71]


def load_model(model_type, checkpoint_path, device, n_in_channels=2):
    if model_type == "crnn":
        from crnn import CRNN
        model = CRNN(n_in_channels=n_in_channels)
    elif model_type == "cnn14":
        from cnn14_sed import CNN14_SED
        model = CNN14_SED(n_in_channels=n_in_channels)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model


@torch.no_grad()
def run_inference(model, feature_dir, device, channel_mode="dual"):
    predictions = {}
    npy_files = sorted([f for f in os.listdir(feature_dir) if f.endswith('.npy')])
    for fname in npy_files:
        feat = np.load(os.path.join(feature_dir, fname))
        if channel_mode == "mel":
            feat = feat[0:1]
        elif channel_mode == "greenwood":
            feat = feat[1:2]
        feat_tensor = torch.from_numpy(feat).float().unsqueeze(0).to(device)
        pred = model(feat_tensor).squeeze(0).cpu().numpy()
        wav_name = fname.replace('.npy', '.wav')
        predictions[wav_name] = pred
    return predictions


def apply_median_filter(predictions, windows_per_class):
    """Apply per-class median filter to predictions."""
    filtered = {}
    for fname, pred in predictions.items():
        new_pred = pred.copy()
        for c_idx in range(len(CLASSES)):
            w = windows_per_class[c_idx]
            if w > 1:
                new_pred[:, c_idx] = median_filter(pred[:, c_idx], size=w)
        filtered[fname] = new_pred
    return filtered


def frames_to_events(frame_preds, threshold=0.5):
    binary = (frame_preds > threshold).astype(int)
    events = []
    for c_idx, cls_name in enumerate(CLASSES):
        col = binary[:, c_idx]
        diff = np.diff(np.concatenate(([0], col, [0])))
        onsets = np.where(diff == 1)[0]
        offsets = np.where(diff == -1)[0]
        for on, off in zip(onsets, offsets):
            onset_sec = on * HOP / SR
            offset_sec = off * HOP / SR
            onset_sec = max(0.0, min(onset_sec, CLIP_DURATION))
            offset_sec = max(0.0, min(offset_sec, CLIP_DURATION))
            if offset_sec > onset_sec:
                events.append((onset_sec, offset_sec, cls_name))
    return events


def compute_event_f1(predictions, gt_df, threshold=0.5):
    """Compute overall event-based F1."""
    ref_items = []
    est_items = []

    for _, row in gt_df.iterrows():
        if row['event_label'] in CLASSES:
            ref_items.append({
                'event_label': row['event_label'],
                'event_onset': row['onset'],
                'event_offset': row['offset'],
                'file': row['filename'],
            })

    for fname, pred in predictions.items():
        events = frames_to_events(pred, threshold=threshold)
        for onset, offset, cls_name in events:
            est_items.append({
                'event_label': cls_name,
                'event_onset': onset,
                'event_offset': offset,
                'file': fname,
            })

    reference = dcase_util.containers.MetaDataContainer(ref_items)
    estimated = dcase_util.containers.MetaDataContainer(est_items)

    metrics = sed_eval.sound_event.EventBasedMetrics(
        event_label_list=CLASSES, t_collar=0.200, percentage_of_length=0.2)

    all_files = set([item['file'] for item in reference] +
                    [item['file'] for item in estimated])
    for fname in all_files:
        ref_f = dcase_util.containers.MetaDataContainer(
            [item for item in reference if item['file'] == fname])
        est_f = dcase_util.containers.MetaDataContainer(
            [item for item in estimated if item['file'] == fname])
        metrics.evaluate(reference_event_list=ref_f, estimated_event_list=est_f)

    return metrics.results_overall_metrics()['f_measure']['f_measure']


def compute_segment_f1(predictions, gt_df, threshold=0.5):
    """Compute overall segment-based F1."""
    ref_items = []
    est_items = []

    for _, row in gt_df.iterrows():
        if row['event_label'] in CLASSES:
            ref_items.append({
                'event_label': row['event_label'],
                'event_onset': row['onset'],
                'event_offset': row['offset'],
                'file': row['filename'],
            })

    for fname, pred in predictions.items():
        events = frames_to_events(pred, threshold=threshold)
        for onset, offset, cls_name in events:
            est_items.append({
                'event_label': cls_name,
                'event_onset': onset,
                'event_offset': offset,
                'file': fname,
            })

    reference = dcase_util.containers.MetaDataContainer(ref_items)
    estimated = dcase_util.containers.MetaDataContainer(est_items)

    metrics = sed_eval.sound_event.SegmentBasedMetrics(
        event_label_list=CLASSES, time_resolution=1.0)

    all_files = set([item['file'] for item in reference] +
                    [item['file'] for item in estimated])
    for fname in all_files:
        ref_f = dcase_util.containers.MetaDataContainer(
            [item for item in reference if item['file'] == fname])
        est_f = dcase_util.containers.MetaDataContainer(
            [item for item in estimated if item['file'] == fname])
        metrics.evaluate(reference_event_list=ref_f, estimated_event_list=est_f)

    return metrics.results_overall_metrics()['f_measure']['f_measure']


def tune_windows(predictions, gt_df, threshold=0.5):
    """Greedy per-class window size tuning on validation set."""
    best_windows = [1] * len(CLASSES)  # 1 = no filtering

    print("\n" + "=" * 60)
    print("TUNING MEDIAN FILTER WINDOWS (greedy per-class)")
    print("=" * 60)

    # Baseline (no filtering)
    baseline_ef1 = compute_event_f1(predictions, gt_df, threshold)
    print(f"Baseline Event F1 (no filter): {baseline_ef1:.4f}\n")

    for c_idx, cls_name in enumerate(CLASSES):
        best_f1 = -1
        best_w = 1

        for w in CANDIDATE_WINDOWS:
            test_windows = best_windows.copy()
            test_windows[c_idx] = w
            filtered = apply_median_filter(predictions, test_windows)
            ef1 = compute_event_f1(filtered, gt_df, threshold)

            if ef1 > best_f1:
                best_f1 = ef1
                best_w = w

        best_windows[c_idx] = best_w
        secs = best_w * HOP / SR
        print(f"  {cls_name:<30s} window={best_w:>3d} ({secs:.2f}s)  F1={best_f1:.4f}")

    # Final results
    filtered = apply_median_filter(predictions, best_windows)
    final_ef1 = compute_event_f1(filtered, gt_df, threshold)
    print(f"\nAfter tuning: Event F1 = {final_ef1:.4f} (was {baseline_ef1:.4f}, +{final_ef1-baseline_ef1:.4f})")

    return best_windows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["crnn", "cnn14"])
    parser.add_argument("--channels", required=True, choices=["mel", "greenwood", "dual", "pcen"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output_dir", default="/mnt/data/1.code/6.evaluation/results_median")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_in_channels = 1 if args.channels in ["mel", "greenwood", "pcen"] else 2

    # Load model
    model = load_model(args.model, args.checkpoint, device, n_in_channels)
    print(f"Model: {args.model}, channels: {args.channels}")

    # ---- Step 1: Tune windows on validation set ----
    print("\n>>> Step 1: Tuning on VALIDATION set")
    if args.channels == "pcen":
        val_feat_dir = "/mnt/data/3.datasets/0.Desed_synt/features_pcen_128/audio/validation/soundscapes"
    else:
        val_feat_dir = "/mnt/data/3.datasets/0.Desed_synt/features_dual_128/audio/validation/soundscapes"
    val_tsv = "/mnt/data/3.datasets/0.Desed_synt/metadata/validation/soundscapes.tsv"

    channel_mode = "mel" if args.channels == "pcen" else args.channels
    val_preds = run_inference(model, val_feat_dir, device, channel_mode)
    val_gt = pd.read_csv(val_tsv, sep='\t')
    print(f"Validation: {len(val_preds)} files, {len(val_gt)} events")

    best_windows = tune_windows(val_preds, val_gt, args.threshold)

    # ---- Step 2: Evaluate on real eval set with tuned windows ----
    print("\n>>> Step 2: Evaluating on REAL eval set with tuned windows")
    if args.channels == "pcen":
        eval_feat_dir = "/mnt/data/3.datasets/0.Desed_synt/features_pcen_128/audio/eval/public"
    else:
        eval_feat_dir = "/mnt/data/3.datasets/0.Desed_synt/features_dual_128/audio/eval/public"
    eval_tsv = "/mnt/data/0.origin_data/0.DESED/metadata/eval/public.tsv"

    eval_preds = run_inference(model, eval_feat_dir, device, channel_mode)
    eval_gt = pd.read_csv(eval_tsv, sep='\t')
    print(f"Eval: {len(eval_preds)} files, {len(eval_gt)} events")

    # Baseline without filtering
    base_event_f1 = compute_event_f1(eval_preds, eval_gt, args.threshold)
    base_seg_f1 = compute_segment_f1(eval_preds, eval_gt, args.threshold)
    print(f"\nWithout median filter:")
    print(f"  Event F1:   {base_event_f1:.4f}")
    print(f"  Segment F1: {base_seg_f1:.4f}")

    # Apply filtering
    filtered_preds = apply_median_filter(eval_preds, best_windows)
    filt_event_f1 = compute_event_f1(filtered_preds, eval_gt, args.threshold)
    filt_seg_f1 = compute_segment_f1(filtered_preds, eval_gt, args.threshold)
    print(f"\nWith median filter:")
    print(f"  Event F1:   {filt_event_f1:.4f} ({filt_event_f1-base_event_f1:+.4f})")
    print(f"  Segment F1: {filt_seg_f1:.4f} ({filt_seg_f1-base_seg_f1:+.4f})")

    # Save results
    results = {
        "model": args.model,
        "channels": args.channels,
        "checkpoint": args.checkpoint,
        "threshold": args.threshold,
        "median_windows": {cls: w for cls, w in zip(CLASSES, best_windows)},
        "without_filter": {
            "event_f1": base_event_f1,
            "segment_f1": base_seg_f1,
        },
        "with_filter": {
            "event_f1": filt_event_f1,
            "segment_f1": filt_seg_f1,
        },
        "improvement": {
            "event_f1": filt_event_f1 - base_event_f1,
            "segment_f1": filt_seg_f1 - base_seg_f1,
        },
    }

    save_path = os.path.join(args.output_dir, f"{args.model}_{args.channels}_median.json")
    with open(save_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {save_path}")


if __name__ == "__main__":
    main()
