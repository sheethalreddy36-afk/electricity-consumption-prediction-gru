import numpy as np
import pandas as pd
import pickle
import os
from sklearn.preprocessing import MinMaxScaler
from src.config import (PROC_DATA_PATH, SCALER_PATH, TARGET_COL,
                         SEQ_LEN, TRAIN_SPLIT)

def load_processed_data():
    df = pd.read_csv(PROC_DATA_PATH, index_col="datetime", parse_dates=True)
    return df[TARGET_COL].values.reshape(-1, 1)   # shape: (N, 1)

def scale_data(data):
    """Fit scaler on train portion only. Save scaler for inference."""
    split = int(len(data) * TRAIN_SPLIT)
    train_data = data[:split]

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(train_data)

    scaled = scaler.transform(data)               # shape: (N, 1)

    os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    print(f"  Scaler saved → {SCALER_PATH}")
    return scaled, scaler, split

def create_sequences(scaled_data, split_idx):
    """
    Slide window to create sequences.
    X shape: (num_samples, SEQ_LEN, 1)
    y shape: (num_samples, 1)
    """
    X, y = [], []
    for i in range(SEQ_LEN, len(scaled_data)):
        X.append(scaled_data[i - SEQ_LEN : i])    # (SEQ_LEN, 1)
        y.append(scaled_data[i])                   # (1,)

    X = np.array(X)   # (N - SEQ_LEN, SEQ_LEN, 1)
    y = np.array(y)   # (N - SEQ_LEN, 1)

    # Train / Val split (preserve time order — NO shuffle)
    train_end = split_idx - SEQ_LEN
    X_train, X_val = X[:train_end], X[train_end:]
    y_train, y_val = y[:train_end], y[train_end:]

    print(f"  X_train: {X_train.shape} | y_train: {y_train.shape}")
    print(f"  X_val  : {X_val.shape}   | y_val  : {y_val.shape}")
    return X_train, y_train, X_val, y_val

def run_preprocessing():
    print("[Phase 2] Preprocessing...")
    data        = load_processed_data()
    scaled, scaler, split = scale_data(data)
    return create_sequences(scaled, split)