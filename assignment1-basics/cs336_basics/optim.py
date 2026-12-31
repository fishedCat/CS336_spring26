import torch
import torch.optim as optim
from collections.abc import Callable
from typing import Optional
import math

class AdamW(optim.Optimizer):
    def __init__(self, params, lr, weight_decay, betas, eps):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}

        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            betas = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                if len(state) == 0:
                    state["t"] = 1
                    state["m"] = torch.zeros_like(p.data)
                    state["v"] = torch.zeros_like(p.data)

                t = state["t"]
                m = state["m"]
                v = state["v"]

                grad = p.grad.data

                # -------------low speed version --------采取原地操作
                m.mul_(betas[0]).add_(grad, alpha=1.0 - betas[0])
                v.mul_(betas[1]).addcmul_(grad, grad, value=1.0 - betas[1])

                lr_t = lr * math.sqrt(1 - betas[1] ** t) / (1 - betas[0] ** t)
                p.data.add_(p.data, alpha=-lr * weight_decay)
                p.data.addcdiv_(m, v.sqrt().add_(eps), value=-lr_t)

                state["t"] = t + 1

                # -------------low speed version --------
                # m = betas[0] * m + (1 - betas[0]) * grad
                # v = betas[1] * v + (1 - betas[1]) * (grad ** 2)

                # 顺序反了
                # p.data -= lr_t * m / (torch.sqrt(v) + eps)
                # p.data -= lr * weight_decay * p.
                
                # state["m"] = m
                # state["v"] = v

        return loss