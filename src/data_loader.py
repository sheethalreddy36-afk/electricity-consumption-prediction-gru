import pandas as pd
import os
from src.config import RAW_DATA_PATH, PROC_DATA_PATH, TARGET_COL

def load_and_save_clean_data():
    print("[Phase 1] Loading raw data...")

    df = pd.read_csv(
        RAW_DATA_PATH,
        sep=";",
        low_memory=False,
        na_values=["?"]          # replace missing marker with NaN
    )

    # Parse datetime from two separate columns
    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H:%M:%S"
    )
    df.set_index("datetime", inplace=True)

    # Keep only what we need
    df = df[[TARGET_COL]].copy()
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")

    # Drop missing rows
    before = len(df)
    df.dropna(inplace=True)
    after = len(df)
    print(f"  Dropped {before - after} missing rows | Remaining: {after}")

    # Save
    os.makedirs(os.path.dirname(PROC_DATA_PATH), exist_ok=True)
    df.to_csv(PROC_DATA_PATH)
    print(f"  Saved → {PROC_DATA_PATH}")
    return df