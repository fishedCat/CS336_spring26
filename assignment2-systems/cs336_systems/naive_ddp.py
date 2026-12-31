import argparse
import os
from copy import deepcopy
from typing import Dict, List, Tuple
import math
import time

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import Dataset, DataLoader
# from torch.utils.data.distributed import DistributedSampler

from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

class ToyModel(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.linear(x)

# class RandDataset(Dataset):
#     def __init__(self, size=1000, device="cuda"):
#         super().__init__()
#         self.size = size
#         self.device = device
#     def __len__(self): 
#         return self.size
#     def __getitem__(self, idx):
#         return torch.randn(64).to(self.device), torch.randn(64).to(self.device)

def single_node( device, x, y, steps=20):
    x = x.to(device)
    y = y.to(device)
    model = ToyModel(64, 64).to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

    for epoch in range(steps):
        # DistributedSampler 内部的随机 shuffle 是需要随机种子的，否则每一轮 epoch 拿到的样本顺序一模一样，没有实现随机
        # sampler.set_epoch(epoch)
        # for x,y in dataloader:

            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            predict = model(x)
            loss = loss_fn(predict, y)
            loss.backward()
            optimizer.step()

    return model


def setup(rank, backend, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group(backend, rank=rank, world_size=world_size)

def naive_ddp(
    rank: int,
    world_size: int,
    steps: int,
    device,
    # model,
    # sampler,
    # dataloader,
    data_size,
    x, y,
    return_dict,
    ):
    setup(rank, "gloo", world_size)
    # setup(rank, "nccl", world_size)

    # mp.spawn 产生的子进程是全新Python解释器，不会继承主进程的 torch 随机种子
    torch.manual_seed(rank)
    model = ToyModel(64, 64).to(device)
    # ========== 手动 broadcast 模型参数：rank0 -> all rank ==========
    for param in model.parameters():
        dist.broadcast(param.data, src=0)
    # 执行完broadcast，所有rank模型参数完全一致
    # 手动同步优化器状态
    # SGD 不需要同步优化器 state，只要模型初始权重一致，训练轨迹就完全重合。而Adam 有独立的动量缓冲区，存在dummy step初始化参数，即更新一次参数
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    # for state in optimizer.state.values():
    #     for k, v in state.items():
    #         if torch.is_tensor(v):
    #             dist.broadcast(v, src=0)

    loss_fn = nn.MSELoss()
    # 数据最好在子进程内部传给GPU
    x = x.to(device)
    y = y.to(device)

    local_data_size = data_size // world_size
    start = rank * local_data_size
    local_x = x[start : start + local_data_size]
    local_y = y[start : start + local_data_size]

    def run_one_step():
        start = time.perf_counter()

        optimizer.zero_grad()
        predict = model(local_x)
        loss = loss_fn(predict, local_y)
        loss.backward()

        grad_start = time.perf_counter()
        for p in model.parameters():
            if p.requires_grad and p.grad is not None:
                # in-place allreduce: 所有进程梯度求和
                dist.all_reduce(p.grad)
                # 除以world_size得到全局平均梯度
                p.grad.div_(world_size)
        grad_end = time.perf_counter()

        optimizer.step()
        end = time.perf_counter()

        return (end - start) * 1e3, (grad_end - grad_start) * 1e3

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
    # 子进程退出前没有销毁进程组，多次运行脚本可能会报错 端口占用/进程组残留
    dist.destroy_process_group()

if __name__ == "__main__":
    '''
    首先一定要注意无法在GPU上运行，因为没有两张卡
    所以测试时间的时候直接设置的就是CPU
    '''


    # 由于多进程直接把model传给mp.spawn会报错，所以只能固定下来随机种子，让每次新创建的ToyModel参数一样
    torch.manual_seed(0)


    # 单进程训练 
    device = torch.device("cpu")
    # device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    steps = 20

    # dataset = RandDataset()
    # sampler = DistributedSampler(dataset)
    # # 用 sampler 时，DataLoader 里不能写 shuffle=True, sampler已经shuffle
    # loader = DataLoader(dataset, batch_size=32, sampler=sampler)

    data_size = 64
    g = torch.Generator(device="cpu")
    g.manual_seed(0)
    x = torch.randn(data_size, 64, generator=g)
    y = torch.randn(data_size, 64, generator=g)

    baseline = single_node(
        device=device,
        # sampler=sampler,
        # dataloader=loader,
        x=x,
        y=y,
        steps=steps,
    )
    baseline_state = {k: v.detach().cpu() for k, v in baseline.state_dict().items()}
    # print(baseline_state)

    # 分布式训练 
    world_size = 2
    # Manager 会单独启动一个管理服务进程；
    # 所有子进程对这个 dict 的读写，本质是进程间通信，向 manager 进程发请求.
    # 所有进程看到的是同一份共享字典，一处修改，全部进程可见
    manager = mp.Manager()
    return_dict = manager.dict()

    # 传给多进程的参数最好都在cpu上，gpu的通信会出问题
    mp.spawn(fn=naive_ddp, 
            args=(world_size, steps, device, 
                # model不能直接传进去，会报错
                # model, 
                # sampler, loader, 
                data_size,
                x, y,
                return_dict,), 
            nprocs=world_size, join=True)

    # print(return_dict)

    ddp_complement = True
    for r in range(world_size):
        ddp_state = return_dict[r]

        for k in baseline_state:
            v_baseline = baseline_state[k]
            v_ddp = ddp_state[k]
            # print(f"key: {k}")
            # print(f"baseline: {v_baseline}")
            # print(f"naive_ddp: {v_ddp}")

            # 严格完全相等
            # if not torch.equal(v_baseline, v_ddp):

            # 带浮点容差,并非完全相等
            # torch.allclose 判断两个张量的每个元素是否足够接近（允许微小浮点误差），返回布尔值 True / False。
            if not torch.allclose(v_baseline, v_ddp):
                ddp_complement = False
                print(f"key: {k}")
                print(f"baseline: {v_baseline}")
                print(f"naive_ddp: {v_ddp}")
                print("naive_ddp 训练得到的权重与单进程训练得到的结果 不一致")
                break
    if ddp_complement:
        print("naive_ddp 训练得到的权重与单进程训练得到的结果 一致")

            