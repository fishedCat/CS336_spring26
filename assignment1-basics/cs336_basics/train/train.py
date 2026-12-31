import torch
import numpy as np
from pathlib import Path
import loguru
from einops import einsum, rearrange
import time
import wandb
from tqdm import tqdm

from cs336_basics.train.config import *
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.transformer import transformer_lm
from cs336_basics.optim import AdamW
from cs336_basics.module import gradient_clipping, lr_cosine_schedule
from cs336_basics.cross_entropy import cross_entropy
from cs336_basics.dataset import *

logger = loguru.logger
dtype_map = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}

def valid(model, valid_data, cfg: Config):
    device = torch.device(cfg.device)

    model.eval()
    loss_list = []
    with torch.no_grad():
        for it in range(cfg.train.valid_iteration):
            data, target = get_batch(
                valid_data,
                batch_size=cfg.data.batch_size,
                context_length=cfg.data.context_length, 
                device=device
            )

            predict = model(data)
            predict = rearrange(predict, "batch seq vocab -> (batch seq) vocab")
            target = rearrange(target, "batch seq -> (batch seq)")
            loss = cross_entropy(predict, target)
            loss_list.append(loss.item())

    model.train()
    return sum(loss_list) / len(loss_list), min(loss_list)


def train(cfg=None):
    if cfg is None:
        cfg = Config()

    output_dir = Path(cfg.train.output_dir)
    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)

    wandb.init(
        project=cfg.wandb.project,
        name=cfg.wandb.name,
        config={
            "data": cfg.data.__dict__,
            "model": cfg.model.__dict__,
            "optim": cfg.optim.__dict__,
            "train": cfg.train.__dict__,
            "wandb": cfg.wandb.__dict__
        }
    )
    wandb.define_metric("train/step")
    wandb.define_metric("train/*", step_metric="train/step")
    wandb.define_metric("valid/*", step_metric="train/step")
    wandb.define_metric("time/*", step_metric="train/step")

    train_data = np.memmap(cfg.data.train_path, dtype=np.uint16)
    valid_data = np.memmap(cfg.data.valid_path, dtype=np.uint16)

    device = torch.device(cfg.device)
    model_dtype = dtype_map[cfg.train.torch_dtype]

    model = transformer_lm(
        vocab_size=cfg.model.vocab_size, 
        context_length=cfg.model.context_length, 
        num_layers=cfg.model.num_layers,
        d_model=cfg.model.d_model, 
        num_heads=cfg.model.num_heads, 
        d_ff=cfg.model.d_ff, 
        rope_theta=cfg.model.theta
    ).to(device=device, dtype=model_dtype)
    optimizer = AdamW(
        params=model.parameters(), 
        lr=cfg.optim.max_learning_rate, 
        weight_decay=cfg.optim.weight_decay, 
        betas=(cfg.optim.beta1, cfg.optim.beta2), 
        eps=cfg.optim.eps
    )

    experiment_dict = {}
    logger.info(f"train start! train_data: {cfg.data.train_path}")
    last_log_time = time.time()
    train_start_time = last_log_time
    best_valid_loss = float("inf")
    tokens_per_step = cfg.data.batch_size * cfg.data.context_length
    pbar = tqdm(total=cfg.train.max_iteration, desc="Training")

    for it in range(cfg.train.max_iteration):
        model.train()
        optimizer.zero_grad()
        
        lr = lr_cosine_schedule(
            it, 
            max_learning_rate=cfg.optim.max_learning_rate, 
            min_learning_rate=cfg.optim.min_learning_rate, 
            warmup_iters=cfg.optim.warmup_iters, 
            cosine_cycle_iters=cfg.optim.cosine_cycle_iters
        )
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        data, target = get_batch(
                train_data,
                batch_size=cfg.data.batch_size,
                context_length=cfg.data.context_length, 
                device=device
        )

        predict = model(data)
        predict = rearrange(predict, "batch seq vocab -> (batch seq) vocab")

        # 这里就是最大的错误，让我搞了这么多天，唉
        # rearrange不会把数据主动从GPU移到CPU上
        # 在测试那里可以看target.shape，并非(batch_size, 1)，而是 (batch_size,)
        # target = rearrange(target, "batch seq -> (batch seq) 1")
        target = rearrange(target, "batch seq -> (batch seq)")

        loss = cross_entropy(predict, target)
        loss.backward()
        gradient_clipping(model.parameters(), cfg.train.max_l2_norm)
        optimizer.step()

        if (it + 1) % cfg.train.log_interval == 0:
            now = time.time()
            step_time = (now - last_log_time) / cfg.train.log_interval
            train_time = now - train_start_time
            tokens_per_sec = cfg.train.log_interval * tokens_per_step / step_time
            log_dict = {
                "train/loss": loss.item(),
                "train/lr": lr,
                "train/step": it+1,
                "time/step_time": step_time,
                "time/train_time": train_time,
                "time/tokens_per_sec": tokens_per_sec,
            }

            logger.info(f"iteration={it+1} loss={loss.item():.4f} lr={lr:.3e} token/s={tokens_per_sec:.1f}")
            wandb.log(log_dict, step=it+1)
            last_log_time = now

            # train_interval、valid_interval 保证是log_interval的整数倍
            if it != 0 and (it + 1) % cfg.train.train_interval == 0:
                ckpt_path = output_dir / f"checkpoint_{it+1}.pt"
                save_checkpoint(model, optimizer, it + 1, ckpt_path)

            if it != 0 and (it + 1) % cfg.train.valid_interval == 0:
                torch.cuda.empty_cache()

                valid_loss, min_valid_loss = valid(model, valid_data, cfg)
                best_valid_loss = min(best_valid_loss, min_valid_loss)

                log_dict["valid/loss"] = valid_loss
                log_dict["valid/best_loss"] = best_valid_loss
                wandb.log(log_dict, step=it+1)

        pbar.update(1)
        if it+1 == cfg.train.max_iteration:
            # train end
            experiment_dict["final_train_loss"] = loss.item()

    pbar.close()
    wandb.finish()

    train_end_time = time.time()
    total_wall_time = train_end_time - train_start_time
    experiment_dict["best_valid_loss"] = best_valid_loss
    experiment_dict["total_wall_time"] = total_wall_time
    return experiment_dict
        
if __name__ == "__main__":
    train()