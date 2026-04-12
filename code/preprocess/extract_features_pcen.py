"""
Extract PCEN-Mel features, saved to features_pcen_128/ directory.
Output shape: [1, 128, 626] single-channel PCEN features.
"""
import os
import sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
from audio_utils_pcen import FeatureExtractorPCEN

# --- Configuration ---
DATA_ROOT = '/mnt/data/3.datasets/0.Desed_synt'
AUDIO_SUBSETS = [
    'audio/train/soundscapes',
    'audio/validation/soundscapes',
    'audio/eval/public'
]
FEAT_ROOT = os.path.join(DATA_ROOT, 'features_pcen_128')

extractor = FeatureExtractorPCEN(sr=16000, n_mels=128)

def process_single_file(file_info):
    src_path, dst_path = file_info
    if os.path.exists(dst_path):
        return
    try:
        feat = extractor.extract_pcen(src_path)
        np.save(dst_path, feat)
    except Exception as e:
        print(f"\nFailed {src_path}: {e}")

def main():
    tasks = []
    print("Scanning audio files...")
    for subset in AUDIO_SUBSETS:
        src_dir = os.path.join(DATA_ROOT, subset)
        dst_dir = os.path.join(FEAT_ROOT, subset)
        os.makedirs(dst_dir, exist_ok=True)
        for f in os.listdir(src_dir):
            if f.endswith('.wav'):
                tasks.append((
                    os.path.join(src_dir, f),
                    os.path.join(dst_dir, f.replace('.wav', '.npy'))
                ))

    print(f"Total: {len(tasks)} files. Output: {FEAT_ROOT}")
    num_workers = min(os.cpu_count(), 16)
    print(f"Using {num_workers} workers...")

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        list(tqdm(executor.map(process_single_file, tasks), total=len(tasks), desc="Extracting PCEN"))

    print("\nDone!")

if __name__ == "__main__":
    main()
