from src.data_loader import load_and_save_clean_data
from src.preprocessing import run_preprocessing
from src.dataset import get_dataloaders
from src.model import DeepGRU
# from src.train import train_model   # ❌ disabled (no retraining)
from src.predict import predict

def main():
    # ── Phase 1: Data Loading ─────────────────────────────
    df = load_and_save_clean_data()

    print("\n[INFO] Data Loaded Successfully")
    print("Shape:", df.shape)

    # ── Phase 2: Preprocessing ───────────────────────────
    X_train, y_train, X_val, y_val = run_preprocessing()

    print("\n[INFO] Preprocessing Completed")
    print("Train Shapes:", X_train.shape, y_train.shape)
    print("Val Shapes:", X_val.shape, y_val.shape)

    # ── Phase 3: Dataset + DataLoader ────────────────────
    train_loader, val_loader = get_dataloaders(
        X_train, y_train, X_val, y_val
    )

    # Check one batch
    for X_batch, y_batch in train_loader:
        print("\n[CHECK] Batch X shape:", X_batch.shape)
        print("[CHECK] Batch y shape:", y_batch.shape)
        break

    print("\n[INFO] Phase 3 Completed Successfully")

    # ── Phase 4: Model Check ─────────────────────────────
    model = DeepGRU()
    print("\n[INFO] Model Initialized")

    for X_batch, y_batch in train_loader:
        output = model(X_batch)
        print("\n[CHECK] Model output shape:", output.shape)
        break

    print("\n[INFO] Phase 4 Completed Successfully")

    # ── Phase 5: Training (SKIPPED) ──────────────────────
    print("\n[INFO] Skipping training (using saved model)")

    # ── Phase 6: Prediction ──────────────────────────────
    preds, actual = predict(X_val, y_val)

    print("\n[INFO] Phase 6 Completed Successfully")


if __name__ == "__main__":
    main()