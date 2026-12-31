import torch
from einops import einsum, rearrange

def softmax(x: torch.Tensor, i: int):
    values, indices = torch.max(x, dim=i, keepdim=True)
    x = x - values
    exp_x = torch.exp(x)

    fm = exp_x.sum(dim=i, keepdim=True)
    return exp_x/fm

def scaled_dot_product_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: bool):
    # Q/K/V [batch_size,…,seq_len,d_k] -> [batch_size,…,d_v]
    d_k = torch.tensor(query.shape[-1], device=query.device, dtype=query.dtype)
    score = einsum(query, key, "... n d_k, ... m d_k -> ... n m")
    score = score * torch.rsqrt(d_k)
    
    if mask is not None:
        score = score.masked_fill(~mask, -torch.inf)
    weight = softmax(score, -1)
    attention = einsum(weight, value, "... n m, ... m d_k -> ... n d_k")
    return attention

import math
def lr_cosine_schedule(it: int, max_learning_rate: float, min_learning_rate: float, warmup_iters: int, cosine_cycle_iters: int):
    if it < warmup_iters:
        return it / warmup_iters * max_learning_rate
    elif it <= cosine_cycle_iters:
        cos_ = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
        cos_iter =  math.cos(math.pi * cos_)
        add_iter = (1 + cos_iter) * (max_learning_rate - min_learning_rate)
        return min_learning_rate + add_iter / 2
    else:
        return min_learning_rate

import torch.nn as nn
from typing import Iterable
def gradient_clipping(parameters: Iterable[nn.Parameter], max_l2_norm: float, eps=1e-6):

    total_norm = 0.0
    for p in parameters:
        if p is not None and p.grad is not None:
            param_norm = p.grad.norm(2).detach()
            total_norm += param_norm ** 2
    
    total_norm = torch.sqrt(total_norm)
    factor = max_l2_norm / (total_norm + eps)

    if factor < 1.0:
        for p in parameters:
            g = p.grad
            if g is None:
                continue

            g.mul_(factor)