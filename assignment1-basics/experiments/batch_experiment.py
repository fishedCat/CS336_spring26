from cs336_basics.train.train import *
from cs336_basics.train.config import *
from experiments.experiment_log import *

def batch_sweep(batch, num):
    cfg = Config()
    cfg.data.batch_size = batch
    cfg.wandb.name = f"batch={batch:.1e}"
    experiment_res = train(cfg)
    # experiment_res = {
    #     "best_valid_loss": 1.0,
    #     "final_train_loss": 1.0,
    #     "total_wall_time": 10000,
    # }
    # print(cfg.optim.max_learning_rate)
    
    try:
        path = auto_log_experiment(
            log_dir="experiments/log/batch",
            cfg=cfg,
            file_name=f"batch_sweep_{num}.md",
            # config_path="cs336_basics/train/config.py",
            experiment_name=f"batch_sweep_{lr}",
            results={
                "best_valid_loss": experiment_res["best_valid_loss"],
                "final_train_loss": experiment_res["final_train_loss"],
                "total_wall_time": experiment_res["total_wall_time"],
            },
        )
        print(f"日志已生成: {path}")
    except FileNotFoundError as e:
        print(f"测试需要 config.py 文件: {e}")

if __name__ == "__main__":
    batch_list = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    
    it = 1
    for batch in batch_list:
        batch_sweep(batch, it)
        it += 1