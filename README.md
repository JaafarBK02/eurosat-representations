# EuroSAT: how much do pretrained satellite representations help when labels are scarce?

CMPE 252 final project, Jaafar Ben Khaled (SJSU, Fall 2026).

Compares four representations for land-cover classification on EuroSAT (27,000 Sentinel-2 patches, 13 bands, 10 classes) at 1%, 10% and 100% of the labels, over 3 seeds:
E1 handcrafted band statistics + spectral indices (Random Forest), E2 PCA (RBF-SVM), E3 frozen ImageNet ResNet-18 on RGB, E4 frozen SSL4EO-S12 ResNet-18 (MoCo) on 13 bands (linear probe).

**Main result:** with 1% of the labels, ImageNet features reach 85.1% accuracy vs 79.2% for SSL4EO, 75.2% for handcrafted indices and 63.1% for PCA.

## How to run
1. Open `eurosat_representations.ipynb` in Google Colab (GPU recommended; CPU works but feature extraction takes over 1 hour).
2. Run all cells in order. The notebook installs TorchGeo, downloads EuroSAT, extracts features, trains the classifiers and prints the results table and the plot (`label_curve.png`).

## Files
- `eurosat_representations.ipynb`: full pipeline with outputs
- `label_curve.png`: macro-F1 vs label budget
- `CMPE252_Report_Overleaf.pdf`: final report
