# Notebooks

## training.ipynb

The full training notebook run on Google Colab (T4 GPU).

### Notebook structure

| Cell | Purpose |
|------|---------|
| 1 | Mount Google Drive |
| 2 | Install libraries |
| 3 | All imports + paths |
| 4 | Verify 56,236 .npy files |
| 5 | Load file paths and labels |
| 6 | Stratified 70/15/15 split |
| 7 | FastMachineDataset class |
| 8 | DataLoaders + class weights |
| 9 | ResidualCNN model definition |
| 10 | wandb login |
| 11 | Training loop (30 epochs) |
| 12 | Plot training curves |
| 13 | Test evaluation + confusion matrix |

### To reproduce training

1. Upload the `Students` dataset to Google Drive
2. Run `scripts/precompute_spectrograms.py` to create `.npy` files
3. Open the notebook in Google Colab
4. Set Runtime → T4 GPU
5. Run all cells

### Key training results

- Epoch 1:  Val=89.60%
- Epoch 10: Val=99.30%
- Epoch 20: Val=99.95%
- Epoch 27: Val=99.98% ← **Best model saved**
- Epoch 30: Val=99.95%
