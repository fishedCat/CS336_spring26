import torch
from .module import softmax

def cross_entropy(x: torch.Tensor, tar: torch.Tensor):
    # x [batch_size, vocab_size]
    x_max = torch.amax(x, dim=-1, keepdim=True)
    x = x - x_max

    correct = x[torch.arange(x.shape[0]), tar]
    x_log = - correct + torch.logsumexp(x, dim=-1)

    return torch.mean(x_log)