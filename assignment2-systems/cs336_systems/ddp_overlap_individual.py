import os
from typing import Dict, List, Tuple
import math

import torch
import torch.nn as nn
import torch.distributed as dist

from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

'''
反向传播计算梯度中：
    每当某一个参数的梯度累加全部完成，就触发 post_accumulate_grad_hook
    hook内部立刻启动异步 all_reduce(非阻塞)，把这个参数梯度求和
    ✨【重叠核心】：这个参数的通信可以和下一层参数的反向梯度计算并行跑！
    所以，要注意：loss.backward() 函数 return 了，但很多all-reduce通信可能还在GPU上跑，没完成！
对于具体过程的补充：
    不是 刚算出梯度分片就触发 hook，是这个参数的梯度全部累加完成之后才触发 hook，post_accumulate 保证 多次梯度累加场景下不会提前触发
    loss.backward() 只是反向计算结束，通信可能还没完成！所以必须显式调用 finish_gradient_synchronization()，等待所有通信 handle 完成
    不能在 hook 内部除以 world_size！。顺序必须：allreduce 全部完成 → 再除以 world_size
        1. 虽然在数学上两者结果一致，但是 dist.all_reduce(..., async_op=True) 是非阻塞异步通信
            all_reduce 只是提交通信任务给 NCCL 流，函数立刻返回，而通信还在 GPU 后台运行，还没有读完 param.grad 内存！
        如果在hook里做 param.grad /= W：这一步是原地 in-place 修改张量内存
            GPU 通信还在后台读 grad 内存，立刻原地覆盖这块内存。NCCL 读到的值会被污染，出现 race condition，结果可能是随机、NaN、脏数据
        2. 每个参数触发 hook，就要单独跑一次 grad /= W。整个模型就会启动大量微小的 kernel，GPU kernel 启动开销大，效率低
'''
class DDP(nn.Module):
    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        # 保存所有异步通信的work handle
        self.handles: list[dist.Work] = []

        # Step1: 初始化时广播模型参数，保证所有rank初始权重一致
        for param in self.module.parameters():
            dist.broadcast(param.data, src=0)

        # Step2: 给每个参数注册梯度hook：梯度一产生就发起allreduce
        def grad_hook(param: torch.Tensor):
            if self.world_size == 1:
                return
            if param.grad is None:
                return 

            # 异步all_reduce，非阻塞，返回work handle
            handle = dist.all_reduce(param.grad, async_op=True)
            self.handles.append(handle)

        for param in self.module.parameters():
            if param.requires_grad:
                # post_accumulate_grad_hook 严格保证：param.grad 已经就绪，且只触发一次，适合启动异步 dist.all_reduce
                param.register_post_accumulate_grad_hook(grad_hook)

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self):
        # 等待所有异步all-reduce通信全部完成
        for handle in self.handles:
            handle.wait()

        if self.world_size > 1:
            for p in self.module.parameters():
                if p.grad is not None:
                    p.grad.div_(self.world_size)
        
        # 清空handle列表，给下一次迭代使用
        self.handles.clear()