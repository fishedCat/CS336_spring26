from typing import Optional
from dataclasses import dataclass, field

@dataclass
class DataConfig:
    train_path: str = "model/tinystories_train.uint16.bin"
    valid_path: str = "model/tinystories_valid.uint16.bin"

    batch_size: int = 128
    context_length: int = 256

@dataclass
class ModelConfig:
    vocab_size: int = 10_000
    context_length: int = 256
    num_layers: int = 4
    d_model: int = 512
    num_heads: int = 16
    d_ff: Optional[int] = 1344
    # 2048
    theta: float | None = 10_000.0
    # None

@dataclass
class OptimConfig:
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    max_learning_rate: float = 2e-3
    # 一般为max_lr的10%
    min_learning_rate: float = 2e-4
    # 小模型通常设置为总步数的 5%
    warmup_iters: int = 500
    cosine_cycle_iters: int = 10_000

@dataclass
class TrainConfig:
    output_dir: str = "checkpoints"

    max_iteration: int = 10_000
    valid_iteration: int = 20
    max_l2_norm: float = 1.0

    log_interval: int = 100
    train_interval: int = 1000
    valid_interval: int = 500
    
    # bfloat16训练快，适合找最佳lr和batch的时候用，但是从生成的结果来看不如float32
    torch_dtype: str = "float32"
    
@dataclass
class WandbConfig:
    project: str = "cs336_assignment1"
    name: str = "train"

@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    device: str = "cuda:0"