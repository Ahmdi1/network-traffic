"""
preprocessing.py
----------------
Loads, cleans, and prepares both datasets for model training.
Run this file first before train.py or evaluate.py.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle

SEED = 42
np.random.seed(SEED)

# ── Update these paths to where your CSVs are saved ──
DARKNET_PATH = "dataset/Darknet2020.CSV"
HOST_PATH    = "dataset/Computer Network Traffic.csv"


# ─────────────────────────────────────────
# DATASET 1 — CIC-Darknet2020
# ─────────────────────────────────────────

def preprocess_darknet(path):
    print("Loading Darknet2020...")
    df = pd.read_csv(path, engine='python', on_bad_lines='skip')
    df.columns = df.columns.str.strip()

    # Drop identifier columns that carry no traffic behavior info
    id_cols = ['Flow ID', 'Src IP', 'Dst IP', 'Timestamp']
    id_cols = [c for c in id_cols if c in df.columns]
    df = df.drop(columns=id_cols)

    # Keep only the first Label column (Tor/Non-Tor/VPN/NonVPN)
    label_cols = [c for c in df.columns if c.startswith('Label')]
    target_col = label_cols[0]
    if len(label_cols) > 1:
        df = df.drop(columns=label_cols[1:])

    # Remove infinite values and NaNs
    df = df.replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()
    print(f"Darknet2020 shape after cleaning: {df.shape}")
    print(df[target_col].value_counts())

    # Split features and labels
    X = df.drop(columns=[target_col]).select_dtypes(include=[np.number])
    y_raw = df[target_col]

    # Encode text labels to integers
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    print("Classes:", list(le.classes_))

    # Scale features to zero mean and unit variance
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/test split (80/20), stratified to keep class balance
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=SEED, stratify=y
    )

    # Reshape to (samples, timesteps, features) for LSTM input
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test  = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test, le, scaler


# ─────────────────────────────────────────
# DATASET 2 — Computer Network Traffic
# ─────────────────────────────────────────

def preprocess_host(path, seq_len=10):
    print("\nLoading Computer Network Traffic...")
    df = pd.read_csv(path).drop_duplicates().dropna()

    # Convert date to useful numeric features
    df['date'] = pd.to_datetime(df['date'])
    df['day_of_week']  = df['date'].dt.dayofweek
    df['day_of_month'] = df['date'].dt.day
    df['month']        = df['date'].dt.month
    df = df.sort_values(['l_ipn', 'date']).reset_index(drop=True)

    feature_cols = ['r_asn', 'f', 'day_of_week', 'day_of_month', 'month']

    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])

    # Build non-overlapping sequences of length seq_len per host
    X_list, y_list = [], []
    for host_id, group in df.groupby('l_ipn'):
        values = group[feature_cols].values
        for i in range(0, len(values) - seq_len + 1, seq_len):
            window = values[i:i + seq_len]
            if len(window) == seq_len:
                X_list.append(window)
                y_list.append(host_id)

    X = np.array(X_list)
    y_raw = np.array(y_list)
    print(f"Sequence shape: {X.shape}, Classes: {len(np.unique(y_raw))}")

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test, le, scaler


if __name__ == "__main__":
    # Run preprocessing and save outputs for use by train.py
    X_train_d, X_test_d, y_train_d, y_test_d, le_dark, scaler_dark = preprocess_darknet(DARKNET_PATH)
    X_train_h, X_test_h, y_train_h, y_test_h, le_host, scaler_host = preprocess_host(HOST_PATH)

    # Save processed arrays so train.py can load them directly
    np.save("dataset/X_train_dark.npy", X_train_d)
    np.save("dataset/X_test_dark.npy",  X_test_d)
    np.save("dataset/y_train_dark.npy", y_train_d)
    np.save("dataset/y_test_dark.npy",  y_test_d)

    np.save("dataset/X_train_host.npy", X_train_h)
    np.save("dataset/X_test_host.npy",  X_test_h)
    np.save("dataset/y_train_host.npy", y_train_h)
    np.save("dataset/y_test_host.npy",  y_test_h)

    with open("dataset/encoders.pkl", "wb") as f:
        pickle.dump({"le_dark": le_dark, "le_host": le_host}, f)

    print("\nPreprocessing complete. Files saved to dataset/")
