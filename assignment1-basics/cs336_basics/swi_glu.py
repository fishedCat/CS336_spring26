import torch
import torch.nn as nn
from .linear import Linear

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model

        if not d_ff:
            d_ff = 8.0 / 3.0 * self.d_model
            # 向上取整更接近8/3
            d_ff = int((d_ff + 63) // 64) * 64
            # d_ff = round(int(d_ff / 64.0)) * 64
        self.d_ff = d_ff

        self.w1 = Linear(self.d_model, self.d_ff, device, dtype)
        self.w2 = Linear(self.d_ff, self.d_model, device, dtype)
        self.w3 = Linear(self.d_model, self.d_ff, device, dtype)

    @staticmethod
    def silu(x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.w1(x)
        x3 = self.w3(x)
        silu_x = self.silu(x1)
        return self.w2(silu_x * x3)
        
class SiLU(nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model

        if not d_ff:
            d_ff = 4 * self.d_model
        self.d_ff = d_ff

        self.w1 = Linear(self.d_model, self.d_ff, device, dtype)
        self.w2 = Linear(self.d_ff, self.d_model, device, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.w1(x)
        return self.w2(x * torch.sigmoid(x))
        