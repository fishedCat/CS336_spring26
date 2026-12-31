import torch
import torch.nn as nn
import math

class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len

        k = torch.arange(1, self.d_k // 2 + 1, device=device, dtype=torch.float32)
        fz = self.theta ** ((2*k-2)/self.d_k)
        i = torch.arange(max_seq_len, device=device, dtype=torch.float32).unsqueeze(1)
        theta_ik = i / fz

        self.register_buffer("cos_theta", torch.cos(theta_ik), persistent=False)
        self.register_buffer("sin_theta", torch.sin(theta_ik), persistent=False)
    
    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        cos_end = self.cos_theta[token_positions].to(torch.float32)
        sin_end = self.sin_theta[token_positions].to(torch.float32)

        x_fp32 = x.to(torch.float32)
        # high speed version---------按照两个一对分开，效果比直接索引好
        x_pair = x_fp32.view(*x.shape[:-1], self.d_k // 2, 2)
        x_even = x_pair[..., 0]
        x_odd = x_pair[..., 1]
        # low speed version
        # x_even = x[..., ::2]
        # x_odd = x[..., 1::2]

        while cos_end.dim() < x_even.dim():
            cos_end = cos_end.unsqueeze(cos_end.dim() - 2)
            sin_end = sin_end.unsqueeze(sin_end.dim() - 2)
        
        out_even = cos_end * x_even - sin_end * x_odd
        out_odd = sin_end * x_even + cos_end * x_odd

        out = torch.stack([out_even, out_odd], dim=-1).flatten(-2)
        return out.to(dtype=x.dtype)
