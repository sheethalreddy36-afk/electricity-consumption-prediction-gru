import torch
import torch.nn as nn
from src.config import INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, DROPOUT, OUTPUT_SIZE

class DeepGRU(nn.Module):
    def __init__(self):
        super(DeepGRU, self).__init__()

        self.gru = nn.GRU(
            input_size=INPUT_SIZE,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True,
            dropout=DROPOUT
        )

        self.fc = nn.Linear(HIDDEN_SIZE, OUTPUT_SIZE)

        self._init_weights()

    def _init_weights(self):
        # Xavier init for linear layer
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        out, _ = self.gru(x)
        out = out[:, -1, :]   # last timestep
        out = self.fc(out)
        return out