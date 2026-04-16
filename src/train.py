import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import os
from src.config import EPOCHS, LEARNING_RATE, MODEL_SAVE_PATH, PLOT_DIR
from src.model import DeepGRU

def train_model(train_loader, val_loader):
    print("[Phase 5] Training...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    model     = DeepGRU().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_loss  = float("inf")
    train_losses, val_losses = [], []

    for epoch in range(1, EPOCHS + 1):
        # ── Train ──────────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            preds = model(X_batch)
            loss  = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # ── Validate ───────────────────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                preds    = model(X_batch)
                val_loss += criterion(preds, y_batch).item()
        val_loss /= len(val_loader)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"  Epoch {epoch:02d}/{EPOCHS} | "
              f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
            torch.save(model.state_dict(), MODEL_SAVE_PATH)

    _plot_loss(train_losses, val_losses)
    print(f"  Best Val Loss: {best_val_loss:.6f}")
    print(f"  Model saved → {MODEL_SAVE_PATH}")
    return model

def _plot_loss(train_losses, val_losses):
    os.makedirs(PLOT_DIR, exist_ok=True)
    plt.figure(figsize=(10, 4))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses,   label="Val Loss")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch"); plt.ylabel("MSE Loss")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "loss_curve.png"))
    plt.close()
    print(f"  Loss curve saved → {PLOT_DIR}/loss_curve.png")