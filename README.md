# Network Traffic Classification Using Transformer-Enhanced LSTM Models

## Project Description
This project implements a deep learning pipeline for network traffic classification using a **Transformer-enhanced LSTM** architecture. The model combines LSTM's ability to learn sequential traffic patterns with Transformer multi-head self-attention to focus on important feature relationships. Two publicly available datasets are used for training and evaluation, with results compared against a plain-LSTM baseline model.

This project was developed as part of the **Computer Networks course (Spring 2026)** at the Department of Software Engineering, Faculty of ICT, BUITEMS.

---

## Datasets
| Dataset | Task | Link |
|---|---|---|
| CIC-Darknet2020 | Tor / Non-Tor / VPN / NonVPN Classification | [Kaggle Link](https://www.kaggle.com/datasets/dhoogla/cicdarknet2020) |
| Computer Network Traffic | Host Traffic Fingerprinting (10 classes) | [Kaggle Link](https://www.kaggle.com/datasets/crawford/computer-network-traffic) |

Dataset CSV files are not included in this repo due to size. Download them from the links above and place them in the `dataset/` folder.

---

## Installation

### Requirements
Make sure you have Python 3.8+ installed. Then install all dependencies:

```bash
pip install -r requirements.txt
```

### Or run directly in Google Colab
Upload the notebook from `notebooks/` to Google Colab and run all cells top to bottom.

---

## How to Run the Code

### Option 1 — Google Colab (Recommended)
1. Open `notebooks/Network_Traffic_Transformer_LSTM.ipynb` in Google Colab
2. Upload both dataset CSV files when prompted
3. Run all cells top to bottom
4. Results, curves, and confusion matrices will be saved automatically

### Option 2 — Local Python Scripts
Run scripts from the `src/` folder in this order:

```bash
# Step 1: Preprocess both datasets
python src/preprocessing.py

# Step 2: Train the models
python src/train.py

# Step 3: Evaluate and generate results
python src/evaluate.py
```

> **Note:** Update the file paths inside each script to point to where you saved the CSVs.

---

## Model Architecture

The proposed model is a **Transformer-Enhanced LSTM**:

```
Input
  ↓
LSTM (64 units, return_sequences=True)
  ↓
Dropout (0.3)
  ↓
Multi-Head Self-Attention (4 heads, key_dim=32)
  ↓
Add + LayerNorm  (residual connection)
  ↓
Feed-Forward Block (Dense 64 → Dense 64)
  ↓
Add + LayerNorm  (residual connection)
  ↓
Global Average Pooling
  ↓
Dropout (0.3)
  ↓
Dense (32, ReLU)
  ↓
Output (Softmax — 4 classes for Darknet, 10 classes for Host Traffic)
```

**Total Parameters:**
- Darknet2020 model: 60,900
- Host Traffic model: 62,122

**Training Config:**
- Optimizer: Adam
- Loss: Sparse Categorical Cross-Entropy
- Early Stopping: patience=5 on val_loss
- Darknet2020: 30 epochs, batch size 256
- Host Traffic: 40 epochs, batch size 64

---

## Results Summary

| Model | Dataset | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|---|
| **Transformer-LSTM (proposed)** | Darknet2020 | **93.8%** | **93.8%** | **93.8%** | **93.7%** |
| Baseline LSTM | Darknet2020 | 79.5% | 78.3% | 79.5% | 78.1% |
| **Transformer-LSTM (proposed)** | Host Traffic | **24.3%** | **23.2%** | **24.3%** | **22.3%** |
| Baseline LSTM | Host Traffic | 17.3% | 10.6% | 17.3% | 8.0% |

The Transformer-enhanced LSTM outperformed the plain-LSTM baseline by **+14.3%** accuracy on Darknet2020 and **+7%** on Host Traffic classification.

Full results, confusion matrices, and training curves are available in the `results/` and `figures/` folders.

---

## Repository Structure

```
network-traffic-transformer-lstm/
│
├── README.md
├── requirements.txt
│
├── dataset/
│   └── dataset_link.txt          # Links to Kaggle datasets
│
├── notebooks/
│   └── Network_Traffic_Transformer_LSTM.ipynb
│
├── src/
│   ├── preprocessing.py          # Data loading and cleaning
│   ├── model.py                  # Model architecture definitions
│   ├── train.py                  # Training pipeline
│   └── evaluate.py               # Evaluation and result generation
│
├── results/
│   ├── metrics.txt
│   ├── final_results_summary.csv
│   ├── confusion_matrix_Darknet2020.png
│   ├── confusion_matrix_Computer_Network_Traffic.png
│   ├── confusion_matrix_Baseline_LSTM_-_Darknet2020.png
│   └── confusion_matrix_Baseline_LSTM_-_Computer_Network_Traffic.png
│
├── figures/
│   ├── Darknet2020_curves.png
│   └── Computer_Network_Traffic_curves.png
│
└── report/
    └── final_report.pdf
```

---

## Team Members

| Name | Role |
|---|---|
| Syed Ahmed Kaleem 63518 | Model Design, Training, Evaluation |
| Muhammad Aqdas    63879 | Data Preprocessing, Feature Engineering |
| Bismillah         63797 | Report Writing, GitHub Repository |

**Instructor:** Miss Poma Panezai
**Course:** Computer Networks — Spring 2026
**Department:** Software Engineering
