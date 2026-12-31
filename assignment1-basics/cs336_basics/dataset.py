import torch
import numpy as np
import numpy.typing as npt

def get_batch(dataset: npt.NDArray, batch_size: int, context_length: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
   
    # -----------------------------low speed---------------------------
    # 从dataset中随机采样 batch_size个数据
    # start_idxs = torch.randint(
    #     low=0, 
    #     high=len(dataset) - context_length, 
    #     size=(batch_size,)
    # )

    # x_l = []
    # x_next_l = []
    # for start in start_idxs:
    #     x_ = dataset[start : start + context_length]
    #     x_next_ = dataset[start + 1 : start + 1 + context_length]
        
    #     x_l.append(x_)
    #     x_next_l.append(x_next_)

    # x = np.array(x_l)
    # x_next = np.array(x_next_l)

    # x = torch.from_numpy(x).to(device=device, dtype=torch.long)
    # x_next = torch.from_numpy(x_next).to(device=device, dtype=torch.long)

    # return x, x_next

    # -----------------------------high speed---------------------------
    '''
    1. 整个索引计算在NumPy的C层完成,避开了多次循环
    2. dataset[indices] 使用高级索引（会复制数据），但每个batch内的索引是连续的，CPU缓存命中率高，且NumPy可以优化内存拷贝。
        而第一段的列表 append 方式：每次 dataset[start:start+S] 都是一次独立的内存分配和拷贝
    3. 不再使用列表，low speed version多了Python列表和列表到数组的转换开销
    4. dataset使用np.mmap 意味着数据不在内存中，而是按需从磁盘分页加载
        NumPy 的 __getitem__ 对高级索引有内部优化：
            先排序/合并索引范围，减少重复页访问
            批量触发页错误，磁盘可以预读（readahead）
            连续区间 start:start+context_length 大概率落在相邻页上
        starts 是随机的，每个 start 对应的 context_length 个元素是局部连续的。high speed的高级索引可以
            合并重叠区间（如果两个 start 接近）
            按页对齐批量读取（减少页错误次数）
            利用操作系统预读（顺序读取时磁盘缓存有效）
    '''
    starts = torch.randint(
        low=0, 
        high=len(dataset) - context_length, 
        size=(batch_size,)
    )

    # sample_data (batch_size, context_length + 1)
    offsets = np.arange(context_length + 1, dtype=np.int64)
    indices = starts[:, None] + offsets[None, :]
    sample_data = dataset[indices]

    inputs_np = sample_data[:, :-1]
    targets_np = sample_data[:, 1:]

    inputs = torch.from_numpy(inputs_np).to(device=device, dtype=torch.long)
    targets = torch.from_numpy(targets_np).to(device=device, dtype=torch.long)
    
    return inputs, targets


import torch.nn as nn
import torch.optim as optim

def save_checkpoint(model: nn.Module, optimizer: optim.Optimizer, iteration: int, out):
    checkpoint = {
        "iteration": iteration,
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict()
    }
    torch.save(checkpoint, out)    

def load_checkpoint(src, model: nn.Module, optimizer: optim.Optimizer):
    checkpoint = torch.load(src)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optim_state"])
    return checkpoint["iteration"]