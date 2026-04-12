"""
Comprehensive SED evaluation using sed_eval and psds_eval.
Loads a trained model, runs inference on eval set, computes:
  - Event-based F1 (with 200ms collar)
  - Segment-based F1 (1s segments)
  - PSDS1 & PSDS2

Usage:
    python evaluate.py --model crnn --checkpoint /mnt/data/2.logs/crnn_baseline/best_model.pt
    python evaluate.py --model cnn14 --checkpoint /mnt/data/2.logs/cnn14_baseline/best_model.pt
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch
import sed_eval
import dcase_util
from psds_eval import PSDSEval

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "4.model"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "5.model_cnn14"))

CLASSES = [
    'Alarm_bell_ringing', 'Blender', 'Cat', 'Dog', 'Dishes',
    'Electric_shaver_toothbrush', 'Frying', 'Running_water',
    'Speech', 'Vacuum_cleaner'
]

# Evaluation data paths
EVAL_FEATURE_DIR = "/mnt/data/3.datasets/0.Desed_synt/features_dual_128/audio/validation/soundscapes"
EVAL_TSV = "/mnt/data/3.datasets/0.Desed_synt/metadata/validation/soundscapes.tsv"

OUTPUT_DIR = "/mnt/data/1.code/6.evaluation/results"

# Audio parameters (matching feature extraction)
SR = 16000
HOP = 256
N_FRAMES = 626
CLIP_DURATION = 10.0


def load_model(model_type, checkpoint_path, device, n_in_channels=2):
    """Load trained model from checkpoint."""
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

    print(f"Loaded {model_type} from {checkpoint_path}")
    print(f"  Checkpoint epoch: {ckpt.get('epoch', '?')}, val_f1: {ckpt.get('val_f1', '?')}")
    return model


def frames_to_events(frame_preds, threshold=0.5):
    """
    Convert frame-level predictions [N_FRAMES, N_CLASSES] to event list.
    Returns list of (onset_sec, offset_sec, class_name).
    """
    binary = (frame_preds > threshold).astype(int)
    events = []

    for c_idx, cls_name in enumerate(CLASSES):
        col = binary[:, c_idx]
        # Find contiguous segments of 1s
        diff = np.diff(np.concatenate(([0], col, [0])))
        onsets = np.where(diff == 1)[0]
        offsets = np.where(diff == -1)[0]

        for on, off in zip(onsets, offsets):
            onset_sec = on * HOP / SR
            offset_sec = off * HOP / SR
            # Clip to valid range
            onset_sec = max(0.0, min(onset_sec, CLIP_DURATION))
            offset_sec = max(0.0, min(offset_sec, CLIP_DURATION))
            if offset_sec > onset_sec:
                events.append((onset_sec, offset_sec, cls_name))

    return events


@torch.no_grad()
def run_inference(model, feature_dir, device, channel_mode="dual"):
    """Run model on all features, return per-file predictions."""
    predictions = {}
    npy_files = sorted([f for f in os.listdir(feature_dir) if f.endswith('.npy')])

    for fname in npy_files:
        feat = np.load(os.path.join(feature_dir, fname))  # [2, 128, 626]

        # Channel selection
        if channel_mode == "mel":
            feat = feat[0:1]       # [1, 128, 626]
        elif channel_mode == "greenwood":
            feat = feat[1:2]       # [1, 128, 626]

        feat_tensor = torch.from_numpy(feat).float().unsqueeze(0).to(device)
        pred = model(feat_tensor).squeeze(0).cpu().numpy()  # [626, 10]

        wav_name = fname.replace('.npy', '.wav')
        predictions[wav_name] = pred

    print(f"Inference done: {len(predictions)} files (channel: {channel_mode})")
    return predictions


def build_event_lists(predictions, ground_truth_df, threshold=0.5):
    """
    Build sed_eval compatible event lists using dcase_util.MetaDataContainer.
    Returns dict of {filename: (ref_list, est_list)} for per-file evaluation.
    """
    ref_items = []
    est_items = []

    # Ground truth
    for _, row in ground_truth_df.iterrows():
        if row['event_label'] in CLASSES:
            ref_items.append({
                'event_label': row['event_label'],
                'event_onset': row['onset'],
                'event_offset': row['offset'],
                'file': row['filename'],
            })

    # Predictions
    for fname, pred in predictions.items():
        events = frames_to_events(pred, threshold=threshold)
        for onset, offset, cls_name in events:
            est_items.append({
                'event_label': cls_name,
                'event_onset': onset,
                'event_offset': offset,
                'file': fname,
            })

    reference_event_list = dcase_util.containers.MetaDataContainer(ref_items)
    estimated_event_list = dcase_util.containers.MetaDataContainer(est_items)

    return reference_event_list, estimated_event_list


def eval_event_based(reference, estimated):
    """Event-based evaluation with 200ms collar, evaluated file by file."""
    event_based_metrics = sed_eval.sound_event.EventBasedMetrics(
        event_label_list=CLASSES,
        t_collar=0.200,
        percentage_of_length=0.2,
    )

    # Evaluate file by file
    all_files = set([item['file'] for item in reference] +
                    [item['file'] for item in estimated])

    for fname in all_files:
        ref_file = dcase_util.containers.MetaDataContainer(
            [item for item in reference if item['file'] == fname])
        est_file = dcase_util.containers.MetaDataContainer(
            [item for item in estimated if item['file'] == fname])
        event_based_metrics.evaluate(
            reference_event_list=ref_file,
            estimated_event_list=est_file,
        )

    return event_based_metrics


def eval_segment_based(reference, estimated):
    """Segment-based evaluation with 1s segments, evaluated file by file."""
    segment_based_metrics = sed_eval.sound_event.SegmentBasedMetrics(
        event_label_list=CLASSES,
        time_resolution=1.0,
    )

    all_files = set([item['file'] for item in reference] +
                    [item['file'] for item in estimated])

    for fname in all_files:
        ref_file = dcase_util.containers.MetaDataContainer(
            [item for item in reference if item['file'] == fname])
        est_file = dcase_util.containers.MetaDataContainer(
            [item for item in estimated if item['file'] == fname])
        segment_based_metrics.evaluate(
            reference_event_list=ref_file,
            estimated_event_list=est_file,
        )

    return segment_based_metrics


def eval_psds(predictions, ground_truth_df, duration_df):
    """Compute PSDS1 and PSDS2."""
    # Build detection dataframe
    det_rows = []
    for threshold in np.arange(0.05, 1.0, 0.05):
        for fname, pred in predictions.items():
            events = frames_to_events(pred, threshold=threshold)
            for onset, offset, cls_name in events:
                det_rows.append({
                    'filename': fname,
                    'onset': onset,
                    'offset': offset,
                    'event_label': cls_name,
                })

    if not det_rows:
        print("WARNING: No detections at any threshold, PSDS = 0")
        return 0.0, 0.0

    det_df = pd.DataFrame(det_rows)

    # PSDS1: Cross-trigger tolerant
    psds1_eval = PSDSEval(
        dtc_threshold=0.7,
        gtc_threshold=0.7,
        cttc_threshold=0.3,
        ground_truth=ground_truth_df,
        metadata=duration_df,
    )
    for threshold in np.arange(0.05, 1.0, 0.05):
        det_at_thresh = det_df  # All detections included, PSDS handles thresholds via operating points
        # Filter detections for this threshold
        thresh_rows = []
        for fname, pred in predictions.items():
            events = frames_to_events(pred, threshold=threshold)
            for onset, offset, cls_name in events:
                thresh_rows.append({
                    'filename': fname,
                    'onset': onset,
                    'offset': offset,
                    'event_label': cls_name,
                })
        if thresh_rows:
            thresh_df = pd.DataFrame(thresh_rows)
            psds1_eval.add_operating_point(thresh_df)

    try:
        psds1 = psds1_eval.psds(0.0, 0.0, 100.0).value
    except Exception as e:
        print(f"PSDS1 computation failed: {e}")
        psds1 = 0.0

    # PSDS2: Strict
    psds2_eval = PSDSEval(
        dtc_threshold=0.1,
        gtc_threshold=0.1,
        cttc_threshold=0.3,
        ground_truth=ground_truth_df,
        metadata=duration_df,
    )
    for threshold in np.arange(0.05, 1.0, 0.05):
        thresh_rows = []
        for fname, pred in predictions.items():
            events = frames_to_events(pred, threshold=threshold)
            for onset, offset, cls_name in events:
                thresh_rows.append({
                    'filename': fname,
                    'onset': onset,
                    'offset': offset,
                    'event_label': cls_name,
                })
        if thresh_rows:
            thresh_df = pd.DataFrame(thresh_rows)
            psds2_eval.add_operating_point(thresh_df)

    try:
        psds2 = psds2_eval.psds(0.0, 0.0, 100.0).value
    except Exception as e:
        print(f"PSDS2 computation failed: {e}")
        psds2 = 0.0

    return psds1, psds2


def main():
    parser = argparse.ArgumentParser(description="Evaluate SED model")
    parser.add_argument("--model", required=True, choices=["crnn", "cnn14"])
    parser.add_argument("--checkpoint", required=True, help="Path to best_model.pt")
    parser.add_argument("--channels", default="dual", choices=["mel", "greenwood", "dual"],
                        help="Feature channels: mel, greenwood, or dual (default: dual)")
    parser.add_argument("--eval_feature_dir", default=EVAL_FEATURE_DIR)
    parser.add_argument("--eval_tsv", default=EVAL_TSV)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output_dir", default=OUTPUT_DIR)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Number of input channels
    n_in_channels = 1 if args.channels in ["mel", "greenwood"] else 2

    # Load model
    model = load_model(args.model, args.checkpoint, device, n_in_channels=n_in_channels)

    # Run inference
    predictions = run_inference(model, args.eval_feature_dir, device, channel_mode=args.channels)

    # Load ground truth
    gt_df = pd.read_csv(args.eval_tsv, sep='\t')
    print(f"Ground truth: {len(gt_df)} events, {gt_df['filename'].nunique()} files")

    # ---- 1. Event-based F1 ----
    print("\n" + "=" * 60)
    print("EVENT-BASED EVALUATION (collar=200ms)")
    print("=" * 60)
    ref, est = build_event_lists(predictions, gt_df, threshold=args.threshold)
    event_metrics = eval_event_based(ref, est)
    print(event_metrics)

    # ---- 2. Segment-based F1 ----
    print("\n" + "=" * 60)
    print("SEGMENT-BASED EVALUATION (1s segments)")
    print("=" * 60)
    segment_metrics = eval_segment_based(ref, est)
    print(segment_metrics)

    # ---- 3. PSDS ----
    print("\n" + "=" * 60)
    print("PSDS EVALUATION")
    print("=" * 60)

    # Build duration metadata
    all_files = list(predictions.keys())
    duration_df = pd.DataFrame({
        'filename': all_files,
        'duration': [CLIP_DURATION] * len(all_files),
    })

    psds1, psds2 = eval_psds(predictions, gt_df, duration_df)
    print(f"PSDS1 (cross-trigger tolerant): {psds1:.4f}")
    print(f"PSDS2 (strict):                 {psds2:.4f}")

    # ---- Save results ----
    results = {
        "model": args.model,
        "channels": args.channels,
        "checkpoint": args.checkpoint,
        "threshold": args.threshold,
        "event_based": {
            "f1": event_metrics.results_overall_metrics()['f_measure']['f_measure'],
            "precision": event_metrics.results_overall_metrics()['f_measure']['precision'],
            "recall": event_metrics.results_overall_metrics()['f_measure']['recall'],
        },
        "segment_based": {
            "f1": segment_metrics.results_overall_metrics()['f_measure']['f_measure'],
            "precision": segment_metrics.results_overall_metrics()['f_measure']['precision'],
            "recall": segment_metrics.results_overall_metrics()['f_measure']['recall'],
        },
        "psds1": psds1,
        "psds2": psds2,
    }

    save_path = os.path.join(args.output_dir, f"{args.model}_{args.channels}_eval_results.json")
    with open(save_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {save_path}")

    # Summary
    print("\n" + "=" * 60)
    print(f"SUMMARY — {args.model.upper()} ({args.channels})")
    print("=" * 60)
    print(f"  Event-based F1:    {results['event_based']['f1']:.4f}")
    print(f"  Segment-based F1:  {results['segment_based']['f1']:.4f}")
    print(f"  PSDS1:             {psds1:.4f}")
    print(f"  PSDS2:             {psds2:.4f}")


if __name__ == "__main__":
    main()
