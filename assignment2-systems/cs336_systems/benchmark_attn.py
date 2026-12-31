import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import argparse
import timeit
from jaxtyping import Float, Int
from itertools import product
from einops import rearrange, einsum
import math

from cs336_basics.model import scaled_dot_product_attention
from cs336_basics.nn_utils import cross_entropy

class Attention(nn.Module):
    def __init__(self, 
        d_model: int, 
        context_length: int, 
        batch: int = 8,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16
    ):
        super().__init__()
        self.d_model = d_model
        self.seq_len = context_length
        self.batch = batch
        self.device = device
        self.dtype = dtype

        self.Q = torch.randn(self.batch, self.seq_len, self.d_model, device=device, dtype=dtype, requires_grad=True)
        self.K = torch.randn(self.batch, self.seq_len, self.d_model, device=device, dtype=dtype, requires_grad=True)
        self.V = torch.randn(self.batch, self.seq_len, self.d_model, device=device, dtype=dtype, requires_grad=True)

    def forward(
        self,
        mask: Float[Tensor, "8 seq seq"] | None = None,
    ) -> Float[Tensor, "8 seq dim"]:

        if mask is None:
            mask = torch.tril(torch.ones((self.seq_len, self.seq_len), device=self.device, dtype=torch.bool))
        
        attn_output = scaled_dot_product_attention(K=self.K, Q=self.Q, V=self.V, mask=mask)
        
        return attn_output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--compile", action="store_true")

    args = parser.parse_args()
    print(args)

    batch = 8
    seq_lens = [256,1024,4096,8192,16384]
    # d_models = [16,32,64,128]
    d_models = [16]

    measure_steps = 100
    warmup_steps = 10 

    device = torch.device('cuda')
    dtype = torch.bfloat16

    results = []

    for d_model, seq_len in product(d_models, seq_lens):
        print(f"\n{'='*60}")
        print(f"d_model={d_model}, seq_len={seq_len}, batch_size={batch}")
        print(f"{'='*60}")
    
        try:
            attn = Attention(d_model=d_model, context_length=seq_len).to(device)
            if args.compile:
                attn = torch.compile(attn)
            
            target = torch.randn(batch, seq_len, d_model, device=device, dtype=dtype)

            for _ in range(warmup_steps):
                torch.cuda.synchronize()
                output = attn()
                loss = F.mse_loss(output, target)
                loss.backward()
                torch.cuda.synchronize()


            torch.cuda.synchronize()

            start_time = timeit.default_timer()
            for _ in range(measure_steps):
                output = attn()
                torch.cuda.synchronize()
            end_time = timeit.default_timer()
            forward_time = end_time - start_time
        
            torch.cuda.synchronize()
            mem_before_bwd = torch.cuda.memory_allocated() / 1024**2 # MB
            print(f"反向传播前显存使用: {mem_before_bwd:.2f} MB")
        

            start_time = timeit.default_timer()
            for _ in range(measure_steps):
                output = attn()
                loss = F.mse_loss(output, target)
                loss.backward()
                torch.cuda.synchronize()
            end_time = timeit.default_timer()
            backward_time = end_time - start_time
        

            peak_mem = torch.cuda.max_memory_allocated() / 1024**2  # MB
            print(f"峰值显存: {peak_mem:.2f} MB")
            
            print(f"✅ 前向传播: {forward_time:.3f} ms")
            print(f"✅ 反向传播: {backward_time:.3f} ms")
            
            results.append({
                'd_model': d_model,
                'seq_len': seq_len,
                'forward_ms': forward_time,
                'backward_ms': backward_time,
                'status': 'OK'
            })
            
        except torch.OutOfMemoryError as e:
            print(f"OOM")
            results.append({
                'd_model': d_model,
                'seq_len': seq_len,
                'forward_ms': None,
                'backward_ms': None,
                'status': 'OOM'
            })


    print("\n\n" + "="*80)
    print("实验结果汇总")
    print("="*80)
    print(f"{'d_model':<10}{'seq_len':<10}{'FWD(ms)':<12}{'BWD(ms)':<12}{'Peak Mem(MB)':<15}{'Status'}")
    print("-"*80)

    for r in results:
        if r['status'] == 'OK':
            print(f"{r['d_model']:<10}{r['seq_len']:<10}{r['forward_ms']:<12.3f}{r['backward_ms']:<12.3f}"
                f"{r['status']}")
        else:
            print(f"{r['d_model']:<10}{r['seq_len']:<10}{'N/A':<12}{'N/A':<12}"
                f"{'N/A':<15}{r['status']}")

    # 统计 OOM 情况
    oom_cases = [r for r in results if r['status'] == 'OOM']
    if oom_cases:
        print(f"\n⚠️  OOM 配置 ({len(oom_cases)} 个):")
        for r in oom_cases:
            print(f"  - d_model={r['d_model']}, seq_len={r['seq_len']}")