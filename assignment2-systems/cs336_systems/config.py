from typing import Optional
from dataclasses import dataclass, field

@dataclass
class ModelConfig:
    batch_size: int = 16
    vocab_size: int = 10_000
    context_length: int = 256
    num_layers: int = 4
    d_model: int = 256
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

@dataclass
class ExperimentConfig:
    max_l2_norm: float = 1.0
    # bfloat16训练快，适合找最佳lr和batch的时候用，但是从生成的结果来看不如float32
    torch_dtype: str = "bfloat16"
    device: str = "cuda"

    warmup_iters: int = 5
    # 这两个要保持一致
    cosine_cycle_iters: int = 10
    measure_steps: int = 10

    no_backward: bool = False
    
@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)