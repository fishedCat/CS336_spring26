import torch
import torch.nn as nn
from einops import einsum, rearrange
from .linear import Linear
from .module import softmax, scaled_dot_product_attention
from .RoPE import RotaryPositionalEmbedding

class Causal_multihead_self_attention(nn.Module):
    def __init__(self, d_model, num_heads, max_seq_len=None, theta=None):
        super().__init__()
        self.d_model = d_model
        self.heads = num_heads
        self.d_kv = self.d_model // self.heads

        # self.wq = Linear(self.d_model, self.d_model)
        # self.wk = Linear(self.d_model, self.d_model)
        # self.wv = Linear(self.d_model, self.d_model)
        self.wqkv = Linear(self.d_model, 3*self.d_model)
        self.wo = Linear(self.d_model, self.d_model)

        # 通过theta决定是否使用位置嵌入
        self.theta = theta
        if max_seq_len is not None and theta is not None:
            self.RoPE = RotaryPositionalEmbedding(theta, self.d_kv, max_seq_len)

    def forward(self, x: torch.Tensor, token_pos: torch.Tensor|None = None):
        seq_len = x.shape[-2]
        x_qkv = self.wqkv(x)
        x_q, x_k, x_v = x_qkv.chunk(3, dim=-1)
        # x_q = self.wq(x)
        # x_k = self.wk(x)
        # x_v = self.wv(x)

        Q = rearrange(x_q, "... seq_len (heads d_kv) -> ... heads seq_len d_kv", heads=self.heads, d_kv=self.d_kv)
        K = rearrange(x_k, "... seq_len (heads d_kv) -> ... heads seq_len d_kv", heads=self.heads, d_kv=self.d_kv)
        V = rearrange(x_v, "... seq_len (heads d_kv) -> ... heads seq_len d_kv", heads=self.heads, d_kv=self.d_kv)

        if self.theta is not None and token_pos is not None:
            Q = self.RoPE(Q, token_pos)
            K = self.RoPE(K, token_pos)

        mask = torch.tril(torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool))
        attn = scaled_dot_product_attention(Q, K, V, mask)

        x_o = rearrange(attn, "... heads seq_len d_kv -> ... seq_len (heads d_kv)")
        return self.wo(x_o)