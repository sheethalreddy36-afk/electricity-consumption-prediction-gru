import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_PATH  = os.path.join(BASE_DIR, "data", "raw",
                               "household_power_consumption.txt")
PROC_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaned.csv")
MODEL_SAVE_PATH= os.path.join(BASE_DIR, "outputs", "best_model.pth")
SCALER_PATH    = os.path.join(BASE_DIR, "outputs", "scaler.pkl")
PLOT_DIR       = os.path.join(BASE_DIR, "outputs", "plots")

# ── Feature ────────────────────────────────────────────────────────────────────
TARGET_COL     = "Global_active_power"

# ── Sequence ───────────────────────────────────────────────────────────────────
SEQ_LEN        = 60      # look-back window  (60 minutes)
PRED_LEN       = 1       # predict next 1 step

# ── Model ──────────────────────────────────────────────────────────────────────
INPUT_SIZE     = 1
HIDDEN_SIZE    = 64
NUM_LAYERS     = 2       # deep = 2 stacked GRU layers
DROPOUT        = 0.2
OUTPUT_SIZE    = 1

# ── Training ───────────────────────────────────────────────────────────────────
BATCH_SIZE     = 64
EPOCHS         = 30
LEARNING_RATE  = 0.001
TRAIN_SPLIT    = 0.8     # 80% train, 20% val