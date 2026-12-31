import torch
import triton.testing
import argparse

from cs336_basics.model import scaled_dot_product_attention
from cs336_systems.flash_attn import FlashAttn_Triton

def seq_pow2(seq_min: int, seq_max: int) -> list[int]:
    seq = []
    x = seq_min
    while x <= seq_max:
        seq.append(x)
        x *= 2
    return seq

def run_attn(q, k, v, flash=False, pytorch=False):
    pos = torch.arange(q.shape[1], device=q.device)
    mask = (pos[:, None] >= pos[None, :])

    #------------------------------------forward------------------------------------
    def forward():
        if pytorch:
            scaled_dot_product_attention(q, k, v, mask=mask)
        elif flash:
            ''' apply的操作：
            1. 自动创建一个ctx（context 上下文对象）
            2. 调用静态方法：forward(ctx, Q, K, V, is_causal=False)
            3. 拿到前向输出，并记录计算图，把需要反向用的数据通过 ctx.save_for_backward 保存
            4. 返回输出张量；当后续需要求导时，PyTorch autograd 引擎自动调用 backward(ctx, dO)
            '''
            # apply不支持关键字传参，只能传位置参数
            FlashAttn_Triton.apply(q, k, v, True)
        else:
            print(f"至少选一种进行测试：flash or pytorch")
            raise NotImplementedError

    # warmup (int) - 预热时间（以毫秒为单位）   rep (int) - 重复时间（以毫秒为单位）
    forward_time = float(triton.testing.do_bench(forward, warmup=25, rep=100))

    #------------------------------------backward------------------------------------
    q_b = q.detach().requires_grad_(True)
    k_b = k.detach().requires_grad_(True)
    v_b = v.detach().requires_grad_(True)

    if pytorch:
        o = scaled_dot_product_attention(q_b, k_b, v_b, mask=mask)
    elif flash:
        o = FlashAttn_Triton.apply(q_b, k_b, v_b, True)
    do = torch.randn_like(o)

    def backward():
        torch.autograd.grad(o, (q_b, k_b, v_b), grad_outputs=do, retain_graph=True)
    
    backward_time = float(triton.testing.do_bench(backward, warmup=25, rep=100))

    #------------------------------------forward + backward------------------------------------
    def run_one():
        q_fb = q.detach().requires_grad_(True)
        k_fb = k.detach().requires_grad_(True)
        v_fb = v.detach().requires_grad_(True)

        if pytorch:
            o = scaled_dot_product_attention(q_fb, k_fb, v_fb, mask=mask)
        elif flash:
            o = FlashAttn_Triton.apply(q_fb, k_fb, v_fb, True)

        do = torch.randn_like(o)
        torch.autograd.grad(o, (q_fb, k_fb, v_fb), grad_outputs=do, retain_graph=True)

    run_one_time = float(triton.testing.do_bench(run_one, warmup=25, rep=100))

    return forward_time, backward_time, run_one_time

if __name__ == "__main__":
    parse = argparse.ArgumentParser()
    parse.add_argument("--pytorch", type=bool, default=False)
    parse.add_argument("--flash", type=bool, default=False)
    args = parse.parse_args()

    seq_list = seq_pow2(128, 65536)
    dim_list = seq_pow2(16, 128)
    dtypes = [torch.bfloat16, torch.float32]
    device = torch.device('cuda')

    for seq_len in seq_list:
        for d_model in dim_list:
            for dtype in dtypes:
                q = torch.randn((1, seq_len, d_model), device=device, dtype=dtype)
                k = torch.randn((1, seq_len, d_model), device=device, dtype=dtype)
                v = torch.randn((1, seq_len, d_model), device=device, dtype=dtype)

                f_time, b_time, r_time = run_attn(q, k, v, args.flash, args.pytorch)

                print(f"seq {seq_len} d_model {d_model} dtype {dtype}")
                print(f"forward {f_time} backward {b_time} forward+backward {r_time}")
                print(f"=============================================================")