import torch
import torch.distributed as dist

from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

def naive_ddp(model, world_size):

    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            dist.all_reduce(p.grad)
            p.grad.div_(world_size)

def naive_ddp_flat(model, world_size):
    
    model_grads = []
    model_params = []
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            model_grads.append(p.grad)
            model_params.append(p)

    flat_grads = _flatten_dense_tensors(model_grads)
    dist.all_reduce(flat_grads)
    flat_grads.div_(world_size)
    new_model_grads =_unflatten_dense_tensors(flat_grads, model_grads)

    for p, new_g in zip(model_params, new_model_grads):
        p.grad = new_g
