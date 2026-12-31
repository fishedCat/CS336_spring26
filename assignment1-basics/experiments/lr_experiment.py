from cs336_basics.train.train import *
from cs336_basics.train.config import *
from experiments.experiment_log import *

def lr_sweep(lr, num):
    cfg = Config()
    cfg.optim.max_learning_rate = lr
    cfg.optim.min_learning_rate = lr * 0.1
    cfg.wandb.name = f"lr={lr:.0e}"
    experiment_res = train(cfg)
    # experiment_res = {
    #     "best_valid_loss": 1.0,
    #     "final_train_loss": 1.0,
    #     "total_wall_time": 10000,
    # }
    # print(cfg.optim.max_learning_rate)
    
    try:
        path = auto_log_experiment(
            log_dir="experiments/log/lr",
            cfg=cfg,
            file_name=f"lr_sweep_{num}.md",
            # config_path="cs336_basics/train/config.py",
            experiment_name=f"lr_sweep_{lr}",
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
    lr_list = [1e-4, 2e-4, 3e-4, 5e-4, 8e-4, 1e-3, 2e-3, 3e-3, 5e-3, 8e-3, 1e-2]
    
    it = 1
    for lr in lr_list:
        lr_sweep(lr, it)
        it += 1