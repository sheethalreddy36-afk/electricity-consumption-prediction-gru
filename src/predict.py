import torch
import numpy as np
import pickle
import matplotlib.pyplot as plt
import os
from src.config import MODEL_SAVE_PATH, SCALER_PATH, PLOT_DIR
from src.model import DeepGRU
from src.dataset import PowerDataset
from torch.utils.data import DataLoader

def load_model():
    model = DeepGRU()
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location="cpu"))
    model.eval()
    return model

def load_scaler():
    with open(SCALER_PATH, "rb") as f:
        return pickle.load(f)

def predict(X_val, y_val, n_samples=500):
    print("[Phase 6] Running predictions...")
    model  = load_model()
    scaler = load_scaler()

    # Use first n_samples for visualization
    X_sample = torch.tensor(X_val[:n_samples], dtype=torch.float32)
    y_sample = y_val[:n_samples]

    with torch.no_grad():
        preds_scaled = model(X_sample).numpy()  # (n_samples, 1)

    # Inverse transform back to kW
    preds_actual  = scaler.inverse_transform(preds_scaled)
    actual_values = scaler.inverse_transform(y_sample)

    _plot_predictions(actual_values, preds_actual)
    return preds_actual, actual_values

def _plot_predictions(actual, predicted):
    os.makedirs(PLOT_DIR, exist_ok=True)
    plt.figure(figsize=(14, 5))
    plt.plot(actual,    label="Actual",    alpha=0.8)
    plt.plot(predicted, label="Predicted", alpha=0.8)
    plt.title("Actual vs Predicted — Global Active Power (kW)")
    plt.xlabel("Time Steps"); plt.ylabel("kW")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "prediction.png"))
    plt.close()
    print(f"  Prediction plot saved → {PLOT_DIR}/prediction.png")