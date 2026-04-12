import os
import sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

# 1. Import feature extractor module
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, '3.preprocess'))
from audio_utils_loggreenwood import FeatureExtractor

# --- Configuration ---
DATA_ROOT = '/mnt/data/3.datasets/0.Desed_synt'
AUDIO_SUBSETS = [
    'audio/train/soundscapes',
    'audio/validation/soundscapes',
    'audio/eval/public'
]
# Save features to a separate directory (preserving original data)
FEAT_ROOT = os.path.join(DATA_ROOT, 'features_dual_128')

# Initialize extractor
extractor = FeatureExtractor(sr=16000, n_mels=128)

def process_single_file(file_info):
    """Process a single file (called by multiprocessing workers)."""
    src_path, dst_path = file_info
    
    # Skip if already extracted (resume support)
    if os.path.exists(dst_path):
        return
    
    try:
        # Extract [2, 128, 626] dual-channel features
        feat = extractor.extract_dual_channel(src_path)
        # Save as numpy format
        np.save(dst_path, feat)
    except Exception as e:
        print(f"\nFailed to process {src_path}: {e}")

def main():
    tasks = []
    
    # 2. Scan all audio subsets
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

    print(f"Found {len(tasks)} files. Output: {FEAT_ROOT}")
    
    # 3. Parallel extraction (max_workers = number of CPU cores)
    num_workers = min(os.cpu_count(), 16) 
    print(f"Using {num_workers} workers...")

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Show progress bar
        list(tqdm(executor.map(process_single_file, tasks), total=len(tasks), desc="Processing"))

    print("\nAll features extracted successfully!")

if __name__ == "__main__":
    main()