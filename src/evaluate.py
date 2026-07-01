"""
evaluate.py
-----------
Loads trained models and generates:
  - Accuracy / Loss curves (figures/)
  - Confusion matrix images (results/)
  - Classification report (Accuracy, Precision, Recall, F1)
  - Final comparison table (results/final_results_summary.csv)
  - metrics.txt (results/)
Run this after train.py has completed.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import tensorflow as tf
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report)

# ── Load preprocessed test data ──────────────────────────
X_test_d  = np.load("dataset/X_test_dark.npy")
y_test_d  = np.load("dataset/y_test_dark.npy")
X_test_h  = np.load("dataset/X_test_host.npy")
y_test_h  = np.load("dataset/y_test_host.npy")

with open("dataset/encoders.pkl", "rb") as f:
    encoders = pickle.load(f)
le_dark = encoders["le_dark"]
le_host = encoders["le_host"]

# ── Load trained models ──────────────────────────────────
model_dark    = tf.keras.models.load_model("results/transformer_lstm_darknet2020.keras")
model_host    = tf.keras.models.load_model("results/transformer_lstm_host_traffic.keras")
baseline_dark = tf.keras.models.load_model("results/baseline_lstm_darknet2020.keras")
baseline_host = tf.keras.models.load_model("results/baseline_lstm_host_traffic.keras")

# ── Load training histories ──────────────────────────────
with open("results/histories.pkl", "rb") as f:
    histories = pickle.load(f)
history_dark = histories["history_dark"]
history_host = histories["history_host"]


# ─────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────

def evaluate_model(model, X_test, y_test, class_names, title):
    """Prints classification report and saves confusion matrix as PNG."""
    y_prob = model.predict(X_test)
    y_pred = np.argmax(y_prob, axis=1)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec  = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1   = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    print(f"\n--- {title} ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}\n")
    print(classification_report(
        y_test, y_pred,
        target_names=[str(c) for c in class_names],
        zero_division=0
    ))

    # Confusion Matrix — saved as PNG image
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix - {title}')
    plt.tight_layout()
    fname = f'results/confusion_matrix_{title.replace(" ", "_")}.png'
    plt.savefig(fname, dpi=150)
    plt.show()
    print(f"Saved: {fname}")

    return acc, prec, rec, f1


def plot_curves(history, title):
    """Plots training/validation accuracy and loss curves, saves as PNG."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history['accuracy'], label='Train Accuracy')
    axes[0].plot(history['val_accuracy'], label='Validation Accuracy')
    axes[0].set_title(f'{title} - Accuracy Curve')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()

    axes[1].plot(history['loss'], label='Train Loss')
    axes[1].plot(history['val_loss'], label='Validation Loss')
    axes[1].set_title(f'{title} - Loss Curve')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()

    plt.tight_layout()
    fname = f'figures/{title.replace(" ", "_")}_curves.png'
    plt.savefig(fname, dpi=150)
    plt.show()
    print(f"Saved: {fname}")


# ─────────────────────────────────────────
# Run Evaluation
# ─────────────────────────────────────────

dark_m    = evaluate_model(model_dark,    X_test_d, y_test_d, le_dark.classes_, "Darknet2020")
baseline_dark_m = evaluate_model(baseline_dark, X_test_d, y_test_d, le_dark.classes_, "Baseline_LSTM_Darknet2020")

host_m    = evaluate_model(model_host,    X_test_h, y_test_h, le_host.classes_, "Computer_Network_Traffic")
baseline_host_m = evaluate_model(baseline_host, X_test_h, y_test_h, le_host.classes_, "Baseline_LSTM_Host_Traffic")

plot_curves(history_dark, "Darknet2020")
plot_curves(history_host, "Computer_Network_Traffic")

# ── Final Comparison Table ───────────────────────────────
results_table = pd.DataFrame({
    'Model': [
        'Transformer-LSTM (Darknet2020)', 'Baseline LSTM (Darknet2020)',
        'Transformer-LSTM (Host Traffic)', 'Baseline LSTM (Host Traffic)'
    ],
    'Accuracy':  [dark_m[0], baseline_dark_m[0], host_m[0], baseline_host_m[0]],
    'Precision': [dark_m[1], baseline_dark_m[1], host_m[1], baseline_host_m[1]],
    'Recall':    [dark_m[2], baseline_dark_m[2], host_m[2], baseline_host_m[2]],
    'F1-score':  [dark_m[3], baseline_dark_m[3], host_m[3], baseline_host_m[3]],
})

results_table.to_csv('results/final_results_summary.csv', index=False)
print("\nFinal Results:")
print(results_table.to_string(index=False))

with open('results/metrics.txt', 'w') as f:
    f.write(results_table.to_string(index=False))

print("\nEvaluation complete. All files saved to results/ and figures/")
