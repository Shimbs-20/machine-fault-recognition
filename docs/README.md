# Documentation

## Contents

| File | Description |
|------|-------------|
| `report.pdf` | Full project report (add manually) |

## Report Sections

1. Abstract
2. Introduction
3. Literature Review
4. Dataset — 56,236 audio samples, 6 classes, 5:1 imbalance handling
5. Preprocessing — STFT, Mel filterbank, dB compression, normalization
6. Model Architecture — ResidualCNN-4block with skip connections and GAP
7. Training Strategy — Weighted CrossEntropy, Adam, Cosine Annealing
8. Experimental Results — 99.92% test accuracy, per-class F1 scores
9. Deployment — FastAPI REST API + Docker containerization
10. Conclusion, Limitations, Future Work
11. References (9 papers)
