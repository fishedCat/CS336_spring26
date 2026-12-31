from typing import Type, Any, Dict, List

import torch
from torch.optim import Optimizer
import torch.distributed as dist

class optimizer_sharding(Optimizer):
    def __init__(self, params, optimizer_cls: Type[Optimizer], **kwargs):

        # =========【关键修复】自定义成员变量 写在super前面！=========
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        self.param_to_owner_rank: Dict[torch.Tensor, int] = {}
        self._global_params: List[torch.Tensor] = []
        self._local_params: List[torch.Tensor] = []
        self._local_optimizer: Optimizer | None = None
        self.optimizer_cls = optimizer_cls
        self.kwargs = kwargs

        # 再调用父类构造，父类内部会调用子类的add_param_group
        '''
        super().__init__() 只是调用父类的构造函数代码，但 self 仍然是子类的实例对象。
        父类 __init__ 内部写的 self.add_param_group()，self 仍指向子类实例，于是就会动态绑定到子类重写后的 add_param_group。
        这就是Python的 动态方法查找（动态多态）：方法查找看 self 的实际类型，不看代码写在哪个类里面
        '''
        super().__init__(params, defaults=dict(kwargs))

        # 父类处理完param_groups之后，实例化本地分片优化器
        self._local_optimizer = optimizer_cls(self._local_params, **kwargs)

    def step(self, closure=None, **kwargs):
        # closure 是一个封装了前向、loss计算、反向传播的函数，给那些在 step 内部需要多次重新计算 loss 和梯度的优化器
        '''
        # closure示例
        def closure():
            opt.zero_grad()
            pred = model(x)
            loss = loss_fn(pred, y)
            loss.backward()
            return loss
        '''
        loss = None
        if closure is not None:
            loss = closure()

        self._local_optimizer.step(closure=closure, **kwargs)

        if self.world_size > 1:
            # dist.broadcast 是集合通信：所有参与进程必须执行同一条 broadcast 调用，参数 tensor shape 必须匹配
            # 这里不能只遍历local_params
            for p in self._global_params:
                owner = self.param_to_owner_rank[p]
                dist.broadcast(p.data, src=owner)

        return loss

    def add_param_group(self, param_group: dict[str, Any]):
        super().add_param_group(param_group)

        params = param_group["params"]
        for p in params:
            '''
            使用 if p not in self._global_params 就会报错，张量形状不匹配
            1. tensor in dict：dict的 in 判断的是 对象身份，不会调用 ==，不访问张量数据、不比对 shape。
                先算 hash(p)，即张量对象的哈希，得到的是对象地址，再用 is 判断是否是同一个对象，不会逐元素比较张量。
            2. tensor in list：list 的 in 判断会依次执行 elem == p，对张量就是逐元素值比较。
                如果列表里存在张量和当前p的shape 不同，直接 shape mismatch 报错。
            '''
            if p not in self.param_to_owner_rank:
                owner_rank = len(self._global_params) % self.world_size
                self.param_to_owner_rank[p] = owner_rank

                self._global_params.append(p)

            # 张量不能直接%，hash(p) 是p这个Python对象的地址
            # owner_rank = hash(p) % self.world_size

            if owner_rank == self.rank:
                self._local_params.append(p)

        local_params_group = {k: v for k, v in param_group.items() if k != "params"}
        local_params_group["params"] = self._local_params

        # 训练中途新增 param_group，optimizer_sharding不会自动同步到内部 _local_optimizer，需要手动添加
        if self._local_optimizer is not None:
            self._local_optimizer.add_param_group(local_params_group)