from typing import Dict, List, Tuple
import time

from cs336_systems.benchmark_ddp import ToyModel, setup
from cs336_systems.ddp_overlap_individual import DDP
from cs336_basics.cs336_basics.optimizer import AdamW
from cs336_systems.optimizer_sharding import optimizer_sharding
from cs336_basics.cs336_basics.nn_utils import cross_entropy

def optim_worker(
    rank: int,
    world_size: int,
    device,
    data_size,
    x, y,
    return_dict,
    optim_type: str,
    ):
    setup(rank, "gloo", world_size)

    torch.manual_seed(rank)

    torch.cuda.reset_peak_memory_stats(device)

    model = ToyModel(64, 64).to(device)
    model = DDP(model)

    peak_after_init = float(torch.cuda.max_memory_allocated()) / (1024**2)

    match optim_type:
        case "optim baseline":
            optimizer = AdamW(model.parameters())
        case "optim sharding":
            optimizer = optimizer_sharding(model.parameters(), AdamW)
        case _: 
            print("类型不正确")

    loss_fn = cross_entropy
    x = x.to(device)
    y = y.to(device)

    local_data_size = data_size // world_size
    start = rank * local_data_size
    local_x = x[start : start + local_data_size]
    local_y = y[start : start + local_data_size]

    def run_one_step():
        torch.cuda.reset_peak_memory_stats(device)

        optimizer.zero_grad()
        predict = model(local_x)
        loss = loss_fn(predict, local_y)
        loss.backward()
        model.finish_gradient_synchronization()

        peak_before_optim = float(torch.cuda.max_memory_allocated()) / (1024**2)
        torch.cuda.reset_peak_memory_stats(device)

        optimizer.step()

        peak_after_optim = float(torch.cuda.max_memory_allocated()) / (1024**2)

        return peak_after_init, peak_before_optim, peak_after_optim

    return run_one_step

if __name__ == "__main__":
    '''
    强制用多卡测试，就不继续写了
    '''

    torch.manual_seed(0)
    device = torch.device("cpu")

    data_size = 64
    g = torch.Generator(device="cpu")
    g.manual_seed(0)
    x = torch.randn(data_size, 64, generator=g)
    y = torch.randn(data_size, 64, generator=g)

    manager = mp.Manager()
    return_dict = manager.dict()

    optim_type = "optim baseline"
    world_size = 2

    mp.spawn(
        worker,
        args=(
            world_size,
            device,
            data_size,
            x, y,
            return_dict,
            optim_type: str,
        ),
        nprocs=world_size,
        join=True,
    )