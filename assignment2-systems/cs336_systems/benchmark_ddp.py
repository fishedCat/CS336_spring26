import os
from typing import Dict, List, Tuple
import math
import time
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import Dataset, DataLoader

from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
from cs336_systems.minimal_ddp_flat import naive_ddp, naive_ddp_flat
from cs336_systems.ddp_overlap_individual import DDP

class ToyModel(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.linear(x)

def setup(rank, backend, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group(backend, rank=rank, world_size=world_size)

def ddp_worker(
    rank: int,
    world_size: int,
    steps: int,
    device,
    data_size,
    x, y,
    return_dict,
    ddp_type: str,
    use_nvtx: bool,
    ):
    setup(rank, "gloo", world_size)
    # setup(rank, "nccl", world_size)

    torch.manual_seed(rank)
    model = ToyModel(64, 64).to(device)
    if ddp_type == "ddp overlap individual":
        model = DDP(model)
    else:
        for param in model.parameters():
            dist.broadcast(param.data, src=0)

    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    # 数据最好在子进程内部传给GPU
    x = x.to(device)
    y = y.to(device)

    local_data_size = data_size // world_size
    start = rank * local_data_size
    local_x = x[start : start + local_data_size]
    local_y = y[start : start + local_data_size]

    def nvtx_range(msg: str):
        if not use_nvtx:
            return nullcontext()
        if use_nvtx and rank != 0:
            return nullcontext()
        return torch.cuda.nvtx.range(msg)

    def run_one_step():
        start = time.perf_counter()

        optimizer.zero_grad()
        with nvtx_range("forward"):
            predict = model(local_x)
        with nvtx_range("loss"):
            loss = loss_fn(predict, local_y)
        with nvtx_range("backward"):
            loss.backward()

        grad_start = time.perf_counter()
        with nvtx_range("finish_grad_sync"):
            match ddp_type:
                case "naive ddp":
                    naive_ddp(model, world_size)
                case "minimal ddp flat":
                    naive_ddp_flat(model, world_size)
                case "ddp overlap individual":
                    model.finish_gradient_synchronization()
                case _: 
                    print("类型不正确")
        grad_end = time.perf_counter()

        with nvtx_range("optimizer"):
            optimizer.step()
        end = time.perf_counter()

        return (end - start) * 1e3, (grad_end - grad_start) * 1e3

    if use_nvtx:
        dist.barrier()
        for i in range(3):
            if use_nvtx and rank == 0:
                torch.cuda.nvtx.range_push(f"profile_iter_{i}")

            run_one_step()

            if use_nvtx and rank == 0:
                torch.cuda.nvtx.range_pop()
        dist.barrier()
        return

    run_times = []
    communicate_times = []
    for epoch in range(steps):
        run_one_time, comm_time = run_one_step()
        run_times.append(run_one_time)
        communicate_times.append(comm_time)

    gathered_steps = [None for _ in range(world_size)]
    gathered_comms = [None for _ in range(world_size)]
    dist.all_gather_object(gathered_steps, run_times)
    dist.all_gather_object(gathered_comms, communicate_times)                

    if rank == 0:
        step_max = [max(gathered_steps[r][i] for r in range(world_size)) for i in range(steps)]
        comm_max = [max(gathered_comms[r][i] for r in range(world_size)) for i in range(steps)]

        def mean_std(xs: List[float]) -> Tuple[float, float]:
            m = sum(xs) / len(xs)
            if len(xs) <= 1:
                return m, 0.0
            var = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
            return m, math.sqrt(var)

        step_mean, step_std = mean_std(step_max)
        comm_mean, comm_std = mean_std(comm_max)
        comm_pct = (comm_mean / step_mean) * 100.0 if step_mean > 0 else 0.0

        print(f"run one step time: mean {step_mean} std {step_std}")
        print(f"all rank communicate time: mean {comm_mean} std {comm_std}")
        print(f"单次训练迭代中用于梯度通信的时间: {comm_pct}")

    
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return_dict[rank] = state

    dist.destroy_process_group()

if __name__ == "__main__":
    '''
    首先一定要注意无法在GPU上运行，因为没有两张卡
    所以测试时间的时候直接设置的就是CPU
    '''

    torch.manual_seed(0)
    device = torch.device("cpu")
    # device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

    steps = 20
    data_size = 64
    g = torch.Generator(device="cpu")
    g.manual_seed(0)
    x = torch.randn(data_size, 64, generator=g)
    y = torch.randn(data_size, 64, generator=g)

    world_size = 1
    manager = mp.Manager()

    # naive ddp
    # return_dict = manager.dict()

    # mp.spawn(fn=ddp_worker, 
    #         args=(world_size, steps, device, 
    #             data_size,
    #             x, y,
    #             return_dict,
    #             "naive ddp"), 
    #         nprocs=world_size, join=True)


    # naive ddp + flat grad
    # flat_return_dict = manager.dict()

    # mp.spawn(fn=ddp_worker, 
    #         args=(world_size, steps, device, 
    #             data_size,
    #             x, y,
    #             flat_return_dict,
    #             "minimal ddp flat",), 
    #         nprocs=world_size, join=True)

    # test correct
    # ddp_complement = True
    # for r in range(world_size):
    #     ddp_state = return_dict[r]
    #     flat_ddp_state = flat_return_dict[r]

    #     for k in ddp_state:
    #         v_ddp = ddp_state[k]
    #         v_ddp_flat = flat_ddp_state[k]

    #         if not torch.allclose(v_ddp, v_ddp_flat):
    #             ddp_complement = False
    #             print(f"key: {k}")
    #             print(f"naive_ddp: {v_ddp}")
    #             print(f"flat grad naive_ddp: {v_ddp_flat}")
    #             print("flat grad naive_ddp 训练得到的权重与 naive_ddp 训练得到的结果 不一致")
    #             break
    # if ddp_complement:
    #     print("flat grad naive_ddp 训练得到的权重与 naive_ddp 训练得到的结果 一致")

    # ddp_overlap_individual
    use_nvtx = True
    return_dict = manager.dict()

    mp.spawn(fn=ddp_worker, 
            args=(world_size, steps, device, 
                data_size,
                x, y,
                return_dict,
                "ddp overlap individual",
                use_nvtx,
                ), 
            nprocs=world_size, join=True)