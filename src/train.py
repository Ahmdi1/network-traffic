"""
train.py
--------
Trains the Transformer-LSTM and baseline LSTM on both datasets.
Run preprocessing.py first to generate the .npy files this script loads.
Trained models are saved to the results/ folder.
"""

import numpy as np
import tensorflow as tf
from model import build_transformer_lstm, build_simple_lstm

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ── Load preprocessed data ──────────────────────────────
X_train_d = np.load("dataset/X_train_dark.npy")
X_test_d  = np.load("dataset/X_test_dark.npy")
y_train_d = np.load("dataset/y_train_dark.npy")
y_test_d  = np.load("dataset/y_test_dark.npy")

X_train_h = np.load("dataset/X_train_host.npy")
X_test_h  = np.load("dataset/X_test_host.npy")
y_train_h = np.load("dataset/y_train_host.npy")
y_test_h  = np.load("dataset/y_test_host.npy")

n_classes_dark = len(np.unique(y_train_d))   # 4 classes
n_classes_host = len(np.unique(y_train_h))   # 10 classes

# Early stopping — stops training when val_loss stops improving
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=5, restore_best_weights=True
)

# ── Train Transformer-LSTM on Darknet2020 ───────────────
print("\n=== Training Transformer-LSTM on Darknet2020 ===")
model_dark = build_transformer_lstm(
    timesteps=X_train_d.shape[1],
    n_features=1,
    n_classes=n_classes_dark
)
model_dark.summary()

history_dark = model_dark.fit(
    X_train_d, y_train_d,
    validation_split=0.2,
    epochs=30,
    batch_size=256,
    callbacks=[early_stop],
    verbose=1
)
model_dark.save("results/transformer_lstm_darknet2020.keras")
print("Saved: results/transformer_lstm_darknet2020.keras")

# ── Train Transformer-LSTM on Host Traffic ───────────────
print("\n=== Training Transformer-LSTM on Host Traffic ===")
model_host = build_transformer_lstm(
    timesteps=X_train_h.shape[1],
    n_features=X_train_h.shape[2],
    n_classes=n_classes_host
)

history_host = model_host.fit(
    X_train_h, y_train_h,
    validation_split=0.2,
    epochs=40,
    batch_size=64,
    callbacks=[early_stop],
    verbose=1
)
model_host.save("results/transformer_lstm_host_traffic.keras")
print("Saved: results/transformer_lstm_host_traffic.keras")

# ── Train Baseline LSTM on Darknet2020 ──────────────────
print("\n=== Training Baseline LSTM on Darknet2020 ===")
baseline_dark = build_simple_lstm(
    timesteps=X_train_d.shape[1],
    n_features=1,
    n_classes=n_classes_dark
)
baseline_dark.fit(
    X_train_d, y_train_d,
    validation_split=0.2,
    epochs=15,
    batch_size=256,
    callbacks=[early_stop],
    verbose=0
)
baseline_dark.save("results/baseline_lstm_darknet2020.keras")

# ── Train Baseline LSTM on Host Traffic ──────────────────
print("\n=== Training Baseline LSTM on Host Traffic ===")
baseline_host = build_simple_lstm(
    timesteps=X_train_h.shape[1],
    n_features=X_train_h.shape[2],
    n_classes=n_classes_host
)
baseline_host.fit(
    X_train_h, y_train_h,
    validation_split=0.2,
    epochs=20,
    batch_size=64,
    callbacks=[early_stop],
    verbose=0
)
baseline_host.save("results/baseline_lstm_host_traffic.keras")

# Save history objects for evaluate.py to use when drawing curves
import pickle
with open("results/histories.pkl", "wb") as f:
    pickle.dump({
        "history_dark": history_dark.history,
        "history_host": history_host.history
    }, f)

print("\nAll models trained and saved to results/")
