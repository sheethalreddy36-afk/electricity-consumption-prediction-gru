import torch
from torch.utils.data import Dataset, DataLoader
from src.config import BATCH_SIZE

class PowerDataset(Dataset):
    def __init__(self, X, y):
        # Convert to float32 tensors
        self.X = torch.tensor(X, dtype=torch.float32)  # (N, SEQ_LEN, 1)
        self.y = torch.tensor(y, dtype=torch.float32)  # (N, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def get_dataloaders(X_train, y_train, X_val, y_val):
    train_ds = PowerDataset(X_train, y_train)
    val_ds   = PowerDataset(X_val,   y_val)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                               shuffle=False,  drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                               shuffle=False, drop_last=False)

    print(f"  Train batches: {len(train_loader)} | "
          f"Val batches: {len(val_loader)}")
    return train_loader, val_loader