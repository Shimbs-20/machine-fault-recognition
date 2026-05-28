"""
precompute_spectrograms.py

Run this ONCE before training to precompute all Mel spectrograms
and save them as .npy files. This makes training ~2100x faster
by eliminating repeated audio processing during each epoch.

Usage:
    python scripts/precompute_spectrograms.py \
        --data_dir /path/to/Students \
        --save_dir /path/to/spectrograms \
        --workers 4
"""

import os
import sys
import glob
import argparse
import numpy as np
import librosa
from skimage.transform import resize
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# ── Add src to path ──────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

LABEL_MAP = {
    ("Machine 1", "Normal"):   0,
    ("Machine 1", "Abnormal"): 1,
    ("Machine 2", "Normal"):   2,
    ("Machine 2", "Abnormal"): 3,
    ("Machine 3", "Normal"):   4,
    ("Machine 3", "Abnormal"): 5,
}

def preprocess_and_extract(args, save_dir, sr=22050, duration=4.0,
                            n_mels=128, img_size=128):
    idx, path = args
    save_path = os.path.join(save_dir, f"{idx}.npy")

    if os.path.exists(save_path):
        return idx, "skipped"

    try:
        y, _ = librosa.load(path, sr=sr, mono=True)
        y, _ = librosa.effects.trim(y, top_db=25)
        max_val = np.max(np.abs(y))
        if max_val > 0:
            y = y / max_val
        target_len = int(sr * duration)
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
        else:
            y = y[:target_len]
        mel = librosa.feature.melspectrogram(
            y=y, sr=sr, n_mels=n_mels,
            n_fft=1024, hop_length=512, fmax=8000
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_r  = resize(mel_db, (img_size, img_size), anti_aliasing=True)
        mel_n  = (mel_r - mel_r.mean()) / (mel_r.std() + 1e-8)
        np.save(save_path, mel_n.astype(np.float32))
        return idx, "ok"
    except Exception as e:
        return idx, f"failed: {e}"


def load_file_paths(data_dir):
    file_paths, labels = [], []
    for (machine, condition), label in LABEL_MAP.items():
        folder = os.path.join(data_dir, machine, "machine_data", condition)
        if not os.path.exists(folder):
            print(f"WARNING: {folder} not found")
            continue
        wavs = sorted(glob.glob(os.path.join(folder, "*.wav")))
        for w in wavs:
            file_paths.append(w)
            labels.append(label)
        print(f"Label {label} | {machine} {condition}: {len(wavs)} files")
    return np.array(file_paths), np.array(labels)


def main():
    parser = argparse.ArgumentParser(description="Precompute Mel spectrograms")
    parser.add_argument("--data_dir",  required=True, help="Path to Students folder")
    parser.add_argument("--save_dir",  required=True, help="Where to save .npy files")
    parser.add_argument("--workers",   type=int, default=4, help="Parallel workers")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    file_paths, labels = load_file_paths(args.data_dir)
    print(f"\nTotal files: {len(file_paths)}")

    already = len([f for f in os.listdir(args.save_dir) if f.endswith('.npy')])
    print(f"Already done: {already} / {len(file_paths)}")

    remaining = [
        (idx, path) for idx, path in enumerate(file_paths)
        if not os.path.exists(os.path.join(args.save_dir, f"{idx}.npy"))
    ]
    print(f"Remaining: {len(remaining)}")

    if not remaining:
        print("All files already preprocessed!")
        return

    failed = []
    worker_fn = lambda arg: preprocess_and_extract(arg, args.save_dir)

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(worker_fn, arg): arg for arg in remaining}
        with tqdm(total=len(remaining), desc="Preprocessing") as pbar:
            for future in as_completed(futures):
                idx, status = future.result()
                if "failed" in str(status):
                    failed.append(idx)
                pbar.update(1)

    total_saved = len([f for f in os.listdir(args.save_dir) if f.endswith('.npy')])
    print(f"\nDone! Saved: {total_saved} | Failed: {len(failed)}")

    # Save file paths and labels for training
    np.save(os.path.join(args.save_dir, "file_paths.npy"), file_paths)
    np.save(os.path.join(args.save_dir, "labels.npy"), labels)
    print("Saved file_paths.npy and labels.npy")


if __name__ == "__main__":
    main()
