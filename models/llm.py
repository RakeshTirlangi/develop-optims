import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

class Expert(nn.Module):
    "Single expert network"
    def __init__(self, d_model: int, d_ff: int, dropout: float=0.1):
        super().__init__()
        self.linear_lyr_1 = nn.Linear(d_model, d_ff, bias=False)
        self.linear_lyr_2 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.linear_lyr_1(x)
        x = F.silu(x)
        x = self.dropout(x)
        return self.linear_lyr_2(x)
    