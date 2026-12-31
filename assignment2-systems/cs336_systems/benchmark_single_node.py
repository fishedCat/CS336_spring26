import math
import time
import os
import argparse
from multiprocessing import Manager
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

def setup(rank, backend, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group(backend, rank=rank, world_size=world_size)

def distributed_benchmark(rank, backend, data_size, world_size):
    setup(rank, backend, world_size)

    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
    else:
        device = torch.device("cpu")

    data = torch.rand((data_size,), device=device, dtype=torch.float32)

    for warmup in range(5):
        dist.all_reduce(data)
        if backend == "nccl":
            torch.cuda.synchronize(device)
    
    times = []
    for i in range(50):
        start = time.perf_counter()

        dist.all_reduce(data)
        if backend == "nccl":
            torch.cuda.synchronize(device)

        end = time.perf_counter()

        times.append((end - start) * 1e3)
    
    gather = [None for _ in range(world_size)]
    # 这里的gather包含了所有rank的结果，所有rank都能拿到gather
    dist.all_gather_object(gather, times)

    # 随机选择rank0进行结果统计
    if rank == 0:
        per_iter_max = [max(gather[r][i] for r in range(world_size)) for i in range(50)]
        mean = sum(per_iter_max) / len(per_iter_max)
        var = sum((t - mean) ** 2 for t in per_iter_max) / max(1, len(per_iter_max) - 1)
        std = math.sqrt(var)
        max_time = max(per_iter_max)

        bench_result = {
            # "gather_raw": gather,
            # "per_iter_max": per_iter_max,
            "mean_time": mean,
            "std_time": std,
            "max_time": max_time
        }

        print(f"backend {backend} data_size {data_size} world_size {world_size}")
        print(bench_result)


if __name__ == "__main__":
    backends = ["gloo", "nccl"]
    data_sizes = [
        256 * 1024,
        10 * 256 * 1024,
        100 * 256 * 1024,
        1024 * 256 * 1024,
    ]
    world_sizes = [2, 4, 6]

    for backend in backends:
        for data_size in data_sizes:
            for world_size in world_sizes:
                mp.spawn(fn=distributed_benchmark, 
                    args=(backend, data_size, world_size,), 
                    nprocs=world_size, join=True)
                    # pass
