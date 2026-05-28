"""
Machine Fault Recognition System — Inference Script
Cairo University, Pattern Recognition and Neural Networks, Spring 2026

Usage:
    python infer.py /path/to/data/

Output:
    results.txt  — one prediction (0-5) per line, in numeric file order
    time.txt     — inference time per file in seconds (3 decimal places)
"""

import os
import sys
import glob
import pickle
import time
import warnings

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from model import MachineFaultCNN
from preprocess import preprocess_wav

warnings.filterwarnings("ignore")

LABELS = {
    0: "Machine 1 - Normal",   1: "Machine 1 - Abnormal",
    2: "Machine 2 - Normal",   3: "Machine 2 - Abnormal",
    4: "Machine 3 - Normal",   5: "Machine 3 - Abnormal",
}


def main():
    if len(sys.argv) < 2:
        print("Usage: python infer.py /path/to/data/")
        sys.exit(1)

    data_dir = sys.argv[1]
    if not os.path.exists(data_dir):
        print(f"Error: directory not found: {data_dir}")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = MachineFaultCNN(num_classes=6).to(device)
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl")
    with open(model_path, "rb") as f:
        state_dict = pickle.load(f)
    model.load_state_dict(state_dict)
    model.eval()
    print("Model loaded")

    # CRITICAL: numeric sort — not alphabetical
    wav_files = sorted(
        glob.glob(os.path.join(data_dir, "*.wav")),
        key=lambda x: int(os.path.splitext(os.path.basename(x))[0])
    )

    if not wav_files:
        print(f"No .wav files found in {data_dir}")
        sys.exit(0)

    print(f"Found {len(wav_files)} files")

    results, times = [], []

    for i, file_path in enumerate(wav_files):
        with open(file_path, "rb") as f:
            audio_bytes = f.read()

        t_start = time.time()  # timer starts after file read

        mel    = preprocess_wav(audio_bytes)
        tensor = torch.tensor(mel).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(tensor).argmax(1).item()

        elapsed = round(time.time() - t_start, 3)
        results.append(pred)
        times.append(elapsed)

        if (i + 1) % 10 == 0 or i == 0:
            print(f"[{i+1}/{len(wav_files)}] {os.path.basename(file_path)} "
                  f"-> {pred} ({LABELS[pred]}) | {elapsed:.3f}s")

    with open("results.txt", "w") as f:
        f.write("\n".join(map(str, results)))

    with open("time.txt", "w") as f:
        f.write("\n".join(map(str, times)))

    print(f"\nDone! {len(results)} files | avg {np.mean(times):.3f}s/file")
    print("Output: results.txt  time.txt")


if __name__ == "__main__":
    main()
