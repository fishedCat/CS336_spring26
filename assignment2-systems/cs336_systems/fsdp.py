from typing import Type, Any, Dict, List, Optional
import warnings

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist

from cs336_basics.model import Linear, Embedding

# 过滤 PyTorch 在输入不含梯度时触发的 full backward hook 警告
warnings.filterwarnings(
    "ignore",
    message=r"Full backward hook is firing when gradients are computed with respect to module outputs since no inputs require gradients\.",
    category=UserWarning,
)

class ShardedParamWrapper(nn.Module):
    def __init__(self, module: nn.Module, compute_dtype: torch.dtype | None):
        super().__init__()
        self.module = module
        self.compute_dtype = compute_dtype
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        # ========== Master权重固定FP32，只保存本地分片 ==========
        full_w_fp32 = module.weight.data.clone().float()
        shard_len = full_w_fp32.shape[0] // self.world_size

        start_idx = self.rank * shard_len
        end_idx = start_idx + shard_len

        # self.sharded_master_weight = nn.Parameter(full_w_fp32[start_idx:end_idx].detach().clone())
        self.module._parameters["weight"] = nn.Parameter(full_w_fp32[start_idx:end_idx].detach().clone())
        # 关键 1：纯引用，不注册到 wrapper
        object.__setattr__(self, "sharded_master_weight", self.module.weight)
        # _shard_data：记录分片的 data 值，用来在计算结束后，把module.weight.data还原回分片
        # 前向 / 反向计算阶段，weight 会临时替换成 all-gather 出来的完整权重
        self._shard_data = module.weight.data

         # all-gather拼出来的完整权重，计算用
        self.full_weight: Tensor | None = None

        # 预取缓存，当前层的预取结果
        self.prefetched_full_weight: Tensor | None = None
        # 要预取的 当前层+2
        self.next_prefetch_wrapper: "ShardedParamWrapper" | None = None
        self.prefetch_stream: torch.cuda.Stream | None = torch.cuda.Stream() if torch.cuda.is_available() else None

        # 反向传播需要all gather，保证计算时权重可用。梯度生成完成后，将梯度reduce scatter到对应的进程。梯度计算完成后，释放已收集的权重
        self.module.register_full_backward_pre_hook(self.backward_pre_hook)
        self.module.register_full_backward_hook(self._release_after_backward)

    def _allgather_full_weight(self):
        """
        All-gather：用本地分片拼出完整权重
        如果设置compute_dtype，通信和计算用这个类型；主权重保持FP32
        """
        # 确保 all gather 前预取完成
        if self.prefetch_stream is not None and torch.cuda.is_available():
            torch.cuda.current_stream().wait_stream(self.prefetch_stream)

        # 不读 sharded_master_weight.data，可能放的是 full weight
        # shard = self.sharded_master_weight.data.contiguous()
        shard = self._shard_data.contiguous()
        
        gather_list = [torch.empty_like(shard) for _ in range(self.world_size)]
        # 注意：all_gather 输入必须 contiguous
        dist.all_gather(gather_list, shard)
        full_weight = torch.cat(gather_list, dim=0)

        if self.compute_dtype is not None:
            full_weight = full_weight.to(self.compute_dtype)

        return full_weight

    def forward(self, *args, **kwargs):
        # 当前层前向开始前：在独立的 cuda stream 中触发 i+2 层的 all-gather,实现通信计算重叠
        if self.next_prefetch_wrapper is not None and self.prefetch_stream is not None:
            with torch.cuda.stream(self.prefetch_stream):
                self.next_prefetch_wrapper.prefetched_full_weight = self.next_prefetch_wrapper._allgather_full_weight()
        
        # 收集完整权重用于前向计算
        if self.prefetched_full_weight is not None:
            self.full_weight = self.prefetched_full_weight
            self.prefetched_full_weight = None
        else:
            self.full_weight = self._allgather_full_weight()
        self.module.weight.data = self.full_weight

        output = self.module(*args, **kwargs)
        self._release_full_weight()

        return output

    def _release_full_weight(self):
        """当前层前向传播结束后释放完整权重，恢复当前层权重"""
        self.full_weight = None
        self.prefetched_full_weight = None

        # 把weight还原成分片
        self.module.weight.data = self._shard_data  

    def backward_pre_hook(self, module, grad_output):
        """梯度计算前all gather权重"""
        self.full_weight = self._allgather_full_weight()
        self.module.weight.data = self.full_weight

    def reduce_scatter_grad(self):
        """
        梯度计算完成后
        梯度reduce-scatter：将完整梯度分片，每个rank只保留自己分片的梯度
        """
        if self.module.weight.grad is None:
            return

        # 梯度转回FP32，和master权重类型匹配
        full_grad_fp32 = self.module.weight.grad.float()

        shard_len = full_grad_fp32.shape[0] // self.world_size
        grad_shard_out = torch.empty(
            (shard_len,) + full_grad_fp32.shape[1:],
            dtype=full_grad_fp32.dtype,
            device=full_grad_fp32.device
        )
        grad_chunks = list(torch.chunk(full_grad_fp32, self.world_size, dim=0))
        # reduce_scatter：先通信求完整梯度的和，再让每个 rank 拿到对应分片梯度的 sum
        dist.reduce_scatter(grad_shard_out, grad_chunks, op=dist.ReduceOp.SUM)
        # 注意：跨 rank 求平均 才是真实梯度
        grad_shard_out.div_(self.world_size)
        
        self.sharded_master_weight.grad = grad_shard_out

    def _release_after_backward(self, module, grad_in, grad_out):
        """梯度计算完成后释放权重"""
        self._release_full_weight()

class FSDP(nn.Module):
    def __init__(self, module: torch.nn.Module, compute_dtype: Optional[torch.dtype] = None):
        super().__init__()
        self.module = module
        self.compute_dtype = compute_dtype
        self.sharded_wrappers: List[ShardedParamWrapper] = []
        self._name_to_wrapper: Dict[str, ShardedParamWrapper] = dict()

        # 递归遍历模型，自动包装所有 nn.Linear、nn.Embedding
        self._auto_wrap()

        # 设置预取链：layer[i] 的预取目标是 layer[i+2]
        # 第i层前向跑完，触发i+2层权重收集
        for i in range(len(self.sharded_wrappers)):
            if i + 2 < len(self.sharded_wrappers):
                self.sharded_wrappers[i].next_prefetch_wrapper = self.sharded_wrappers[i+2]

    def forward(self, *inputs, **kwargs): 
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self):
        """完整梯度分片归约，得到本地分片参数的 grad"""
        for wrap in self.sharded_wrappers:
            wrap.reduce_scatter_grad()
        
        sharded_ids = {id(w.sharded_master_weight) for w in self.sharded_wrappers}
        # 归约不在 wrapper 中的层的参数，通信求平均
        for name, param in self.module.named_parameters():
            if id(param) in sharded_ids or param.grad is None:
                continue
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad.div_(dist.get_world_size())

    def _auto_wrap(self,):
        '''
        把 model 里的 model.layers[0].linear 替换成 wrapper 实例,这样才能在调用model前向传播时，实际调用到wrapper.forward
        '''
        for full_name, submod in list(self.module.named_modules()):
            if isinstance(submod, (Linear, Embedding)):
                wrapper = ShardedParamWrapper(submod, self.compute_dtype)

                parent_name = ".".join(full_name.split(".")[:-1])
                attr_name = full_name.split(".")[-1]
                parent_mod = self.module.get_submodule(parent_name) if parent_name else self.module
                setattr(parent_mod, attr_name, wrapper)
                
                self.sharded_wrappers.append(wrapper)
                self._name_to_wrapper[full_name] = wrapper

def fsdp_gather_full_params(fsdp_model: FSDP) -> Dict[str, torch.Tensor]:
    """
    把所有分片参数收集回来，构造完整参数的字典
    Replicated layers (RMSNorm): broadcast from rank 0
    Linear/Embedding: all-gather 拼接，恢复完整权重
    """
    full_param_dict: Dict[str, Tensor] = {}
    # Replicated params (not Linear/Embedding): broadcast from rank0
    for param_name, param in fsdp_model.module.named_parameters():
        submod_name = ".".join(param_name.split(".")[:-1])
        try:
            submod = fsdp_model.module.get_submodule(submod_name)
        except:
            submod = fsdp_model.module

        if not isinstance(submod, (Linear, Embedding)):
            p_clone = param.data.clone()
            dist.broadcast(p_clone, src=0)
            full_param_dict[param_name] = p_clone

    # Sharded Linear/Embedding layers: allgather shards
    for orig_mod_name, wrapper in fsdp_model._name_to_wrapper.items():
        sharded_w = wrapper.sharded_master_weight.data.contiguous()
        gather_list = [torch.empty_like(sharded_w) for _ in range(dist.get_world_size())]
        dist.all_gather(gather_list, sharded_w)
        full_w = torch.cat(gather_list, dim=0)
        
        param_key = f"{orig_mod_name}.weight"
        full_param_dict[param_key] = full_w

    return full_param_dict