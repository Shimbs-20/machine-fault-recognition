# 🔧 Machine Fault Recognition System

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-red.svg)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green.svg)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-ready-blue.svg)](https://docker.com)
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-99.92%25-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Cairo University — Faculty of Engineering**  
> Pattern Recognition and Neural Networks — Spring 2026

A production-grade acoustic machine fault detection system that classifies industrial machine audio into **6 fault classes** using a custom Residual CNN trained on 56,236 audio samples, achieving **99.92% test accuracy**. Deployed as a REST API with FastAPI and containerized with Docker.

---

## 📋 Table of Contents

- [Problem Statement](#-problem-statement)
- [Results](#-results)
- [Architecture](#-architecture)
- [Pipeline](#-pipeline)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [API Usage](#-api-usage)
- [Docker Deployment](#-docker-deployment)
- [Training](#-training)
- [Dataset](#-dataset)
- [References](#-references)

---

## 🎯 Problem Statement

Given a raw `.wav` audio recording of an industrial machine, classify it into one of 6 states:

| Label | Class |
|-------|-------|
| 0 | Machine 1 — Normal |
| 1 | Machine 1 — Abnormal |
| 2 | Machine 2 — Normal |
| 3 | Machine 2 — Abnormal |
| 4 | Machine 3 — Normal |
| 5 | Machine 3 — Abnormal |

---

## 📊 Results

| Metric | Value |
|--------|-------|
| **Test Accuracy** | **99.92%** |
| Best Validation Accuracy | 99.98% |
| Train Accuracy | 99.85% |
| Train ↔ Test Gap | 0.07% (no overfitting) |
| Total Parameters | ~810,000 |
| Avg Inference Time | ~1.6s / file (CPU) |

### Per-Class F1 Scores

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Machine 1 — Normal | 1.00 | 1.00 | 1.00 |
| Machine 1 — Abnormal | 1.00 | 1.00 | 1.00 |
| Machine 2 — Normal | 1.00 | 1.00 | 1.00 |
| Machine 2 — Abnormal | 1.00 | 0.99 | **0.99** |
| Machine 3 — Normal | 1.00 | 1.00 | **1.00** |
| Machine 3 — Abnormal | 1.00 | 1.00 | **1.00** |

---

## 🧠 Architecture

The model is a lightweight **Residual CNN** inspired by He et al. (ResNet, 2016), adapted for audio spectrogram classification:

```
Input: [B, 1, 128, 128] Mel Spectrogram
    ↓
Block 1: Conv(1→32) + BN + ReLU + ResidualBlock(32) + MaxPool + Dropout(0.25)
    ↓  [B, 32, 64, 64]
Block 2: Conv(32→64) + BN + ReLU + ResidualBlock(64) + MaxPool + Dropout(0.25)
    ↓  [B, 64, 32, 32]
Block 3: Conv(64→128) + BN + ReLU + ResidualBlock(128) + MaxPool + Dropout(0.25)
    ↓  [B, 128, 16, 16]
Block 4: Conv(128→256) + BN + ReLU + MaxPool + Dropout(0.25)
    ↓  [B, 256, 8, 8]
Global Average Pooling → [B, 256]
Linear(256→128) + ReLU + Dropout(0.5)
Linear(128→6)
    ↓
Output: [B, 6] logits
```

**Key design choices:**
- **Residual connections** (`y = ReLU(x + F(x))`) prevent vanishing gradients
- **Global Average Pooling** replaces Flatten+Linear, reducing parameters by 256×
- **Weighted CrossEntropy** corrects 5:1 Normal/Abnormal class imbalance
- **Cosine Annealing LR** decays smoothly from 0.001 → 0.00001 over 30 epochs

---

## 🔄 Pipeline

```
Raw .wav file
    ↓ Resample to 22050 Hz
    ↓ Trim silence (top_db=25)
    ↓ Normalize amplitude to [-1, +1]
    ↓ Pad/truncate to 4.0 seconds
    ↓ Mel Spectrogram (128 bands, fmax=8000)
    ↓ Log compression (power_to_dB)
    ↓ Resize to 128×128
    ↓ Normalize: mean=0, std=1
    ↓ ResidualCNN Forward Pass
    ↓ Softmax → argmax
Predicted Class (0-5)
```

---

## 📁 Project Structure

```
machine-fault-recognition/
│
├── 📄 README.md                  ← You are here
├── 📄 requirements.txt           ← Python dependencies
├── 📄 infer.py                   ← Batch inference script (submission format)
├── 📄 .gitignore
│
├── 📁 src/
│   ├── model.py                  ← ResidualCNN architecture
│   └── preprocess.py             ← Audio preprocessing pipeline
│
├── 📁 deployment/
│   ├── main.py                   ← FastAPI REST API
│   ├── Dockerfile                ← Docker container definition
│   └── requirements.txt          ← API-specific dependencies
│
├── 📁 notebooks/
│   └── training.ipynb            ← Google Colab training notebook
│
├── 📁 docs/
│   └── report.pdf                ← Full project report
│
└── 📁 scripts/
    └── precompute_spectrograms.py ← Offline preprocessing script
```

---

## ⚡ Quick Start

### Option 1 — Run inference locally

```bash
# Clone the repository
git clone https://github.com/Shimbs-20/machine-fault-recognition.git
cd machine-fault-recognition

# Install dependencies
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Download model weights (see Releases)
# Place model.pkl in the project root

# Run inference on a folder of .wav files
python infer.py /path/to/data/

# Outputs:
#   results.txt  ← one prediction (0-5) per line
#   time.txt     ← inference time per file in seconds
```

### Option 2 — Run as REST API (Docker)

```bash
cd deployment/
docker build -t machine-fault-api .
docker run -p 8000:8000 machine-fault-api
```

Then open http://localhost:8000/docs for the interactive API.

---

## 🌐 API Usage

### Health Check
```bash
curl http://localhost:8000/health
```
```json
{"status": "ok", "device": "cpu", "model": "ResidualCNN-4block", "classes": 6}
```

### Single File Prediction
```bash
curl -X POST "http://localhost:8000/predict" \
     -F "file=@/path/to/machine_sound.wav"
```
```json
{
  "class_id": 1,
  "class_name": "Machine 1 - Abnormal",
  "confidence": 0.9987,
  "time_ms": 1645.3,
  "all_probs": [0.0004, 0.9987, 0.0002, 0.0003, 0.0002, 0.0002]
}
```

### Python Client
```python
import requests

with open("machine_sound.wav", "rb") as f:
    response = requests.post(
        "http://localhost:8000/predict",
        files={"file": ("sound.wav", f, "audio/wav")}
    )

result = response.json()
print(f"Class: {result['class_name']}")
print(f"Confidence: {result['confidence']*100:.2f}%")
```

---

## 🐳 Docker Deployment

The Docker image packages the complete inference environment:

```bash
# Build
docker build -t machine-fault-api ./deployment/

# Run (CPU)
docker run -p 8000:8000 machine-fault-api

# Run (GPU - requires nvidia-docker)
docker run --gpus all -p 8000:8000 machine-fault-api
```

The container includes Python 3.12, PyTorch, librosa, scikit-image, and all audio processing dependencies. No local installation needed on the target machine.

---

## 🏋️ Training

Training was performed on Google Colab (T4 GPU) with the following configuration:

| Hyperparameter | Value |
|---------------|-------|
| Epochs | 30 |
| Batch size | 64 |
| Learning rate | 0.001 (cosine annealing → 0.00001) |
| Optimizer | Adam (β₁=0.9, β₂=0.999, wd=1e-4) |
| Loss | Weighted CrossEntropy (balanced class weights) |
| Input size | 128×128 Mel spectrogram |
| Sample rate | 22,050 Hz |
| Duration | 4.0 seconds |

Training curves: loss dropped from 433.6 → 3.0 over 30 epochs with no overfitting.

Experiments tracked with [Weights & Biases](https://wandb.ai).

---

## 📦 Dataset

The dataset contains 56,236 `.wav` recordings from 3 industrial machine types:

| Class | Files | Split |
|-------|-------|-------|
| Machine 1 Normal | 16,200 | 70/15/15 stratified |
| Machine 1 Abnormal | 3,176 | 70/15/15 stratified |
| Machine 2 Normal | 16,200 | 70/15/15 stratified |
| Machine 2 Abnormal | 3,240 | 70/15/15 stratified |
| Machine 3 Normal | 14,400 | 70/15/15 stratified |
| Machine 3 Abnormal | 3,020 | 70/15/15 stratified |

Dataset provided by Cairo University, Faculty of Engineering.

---

## 📚 References

1. He, K. et al. (2016). *Deep Residual Learning for Image Recognition.* CVPR.
2. Purohit, H. et al. (2019). *MIMII Dataset: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection.* DCASE.
3. Hershey, S. et al. (2017). *CNN Architectures for Large-Scale Audio Classification.* ICASSP.
4. Ioffe, S. & Szegedy, C. (2015). *Batch Normalization.* ICML.
5. Kingma, D.P. & Ba, J. (2015). *Adam: A Method for Stochastic Optimization.* ICLR.

---

## 👤 Author

**Youssef Mostafa Shemela**  
Mechatronics Engineering — Cairo University (Class of 2026)  
[LinkedIn](https://www.linkedin.com/in/youssef-shemela-491253268) | [GitHub](https://github.com/Shimbs-20)

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
