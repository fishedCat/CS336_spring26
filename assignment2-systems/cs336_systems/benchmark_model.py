import argparse
import statistics as stats
from dataclasses import fields
import timeit
from einops import rearrange
from config import *
import torch.cuda.nvtx as nvtx
from contextlib import nullcontext
from torch.amp import GradScaler

import cs336_basics
from cs336_basics.data import *
from cs336_basics.model import *
from cs336_basics.nn_utils import *
from cs336_basics.optimizer import *

dtype_map = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}
MODEL_SIZE = {
    "small":  dict(d_model=768,  d_ff=3072,  num_layers=12, num_heads=12),
    "medium": dict(d_model=1024, d_ff=4096,  num_layers=24, num_heads=16),
    "large":  dict(d_model=1280, d_ff=5120,  num_layers=36, num_heads=20),
    "xl":     dict(d_model=1600, d_ff=6400,  num_layers=48, num_heads=25),
    "2.7b":   dict(d_model=2560, d_ff=10240, num_layers=32, num_heads=32),
}
model_defaults = {f.name: f.default for f in fields(ModelConfig)}
optim_defaults = {f.name: f.default for f in fields(OptimConfig)}
experiment_defaults = {f.name: f.default for f in fields(ExperimentConfig)}



def run_one_step(model, optimizer, args, data, target, autocast_ctx):   
    with autocast_ctx:
        with nvtx.range("forward"):
            predict = model(data)
            predict = rearrange(predict, "batch seq vocab -> (batch seq) vocab")
        with nvtx.range("loss"):
            loss = cross_entropy(predict, target)

    if not args.experiment.no_backward:
        if not isinstance(autocast_ctx, nullcontext):
            scaler = GradScaler()

        with nvtx.range("backward"):
            if isinstance(autocast_ctx, nullcontext):
                loss.backward()
            else:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            torch.cuda.synchronize()

        with nvtx.range("clip_gradient"):
            clip_gradient(model.parameters(), args.experiment.max_l2_norm)

        with nvtx.range("optimizer"):
            if isinstance(autocast_ctx, nullcontext):
                optimizer.step()
            else:
                scaler.step(optimizer)
                scaler.update()  


def run_model(args, autocast_ctx, memory_profile, JIT_compile):
    
    model_device = torch.device(args.experiment.device)
    model_dtype = dtype_map[args.experiment.torch_dtype]

    model = BasicsTransformerLM(
        vocab_size=args.model.vocab_size,
        context_length=args.model.context_length,
        d_model=args.model.d_model,
        num_layers=args.model.num_layers,
        num_heads=args.model.num_heads,
        d_ff=args.model.d_ff,
        rope_theta=args.model.theta,
    ).to(device=model_device, dtype=model_dtype)
    if JIT_compile:
        model = torch.compile(model)

    model.train()
    optimizer =  AdamW(
        model.parameters()
    )

    with nvtx.range("warmup"):
        for it in range(args.experiment.warmup_iters):
            data = torch.randint(0, args.model.vocab_size, (args.model.batch_size, args.model.context_length), device=model_device, dtype=torch.long)
            target = torch.randint(0, args.model.vocab_size, (args.model.batch_size*args.model.context_length, ), device=model_device, dtype=torch.long)

            run_one_step(model, optimizer, args, data, target, autocast_ctx)


    torch.cuda.synchronize()
    times = []
    if memory_profile:
        torch.cuda.memory._record_memory_history(max_entries=1000000)


    with nvtx.range("measure"):
        for it in range(args.experiment.measure_steps):
            data = torch.randint(0, args.model.vocab_size, (args.model.batch_size, args.model.context_length), device=model_device, dtype=torch.long)
            target = torch.randint(0, args.model.vocab_size, (args.model.batch_size*args.model.context_length, ), device=model_device, dtype=torch.long)

            start_time = timeit.default_timer()
            run_one_step(model, optimizer, args, data, target, autocast_ctx)
            end_time = timeit.default_timer()
            times.append(end_time - start_time)

    if memory_profile:
        torch.cuda.synchronize()
        out_path = "memory_profile.pickle"
        torch.cuda.memory._dump_snapshot(out_path)
        torch.cuda.memory._record_memory_history(enabled=None)

    return times

def evaluate_res(args, times):
    mean_time = stats.mean(times)
    std_time = stats.pstdev(times) if len(times) > 1 else 0.0

    tokens_per_step = args.model.batch_size * args.model.context_length
    tokens_per_sec = tokens_per_step / mean_time if mean_time > 0 else float("inf")

    mode = "forward" if args.experiment.no_backward else "forward+backward"
    print("--------------------------One Evaluate-------------------------------")
    print(f"[device={args.experiment.device}] mode={mode}")
    print(f"B={args.model.batch_size} S={args.model.context_length} V={args.model.vocab_size}")
    print(f"warmup={args.experiment.warmup_iters} measure={args.experiment.measure_steps}")
    print(f"step time: mean={mean_time*1e3:.3f} ms, std={std_time*1e3:.3f} ms, tok/s={tokens_per_sec:.1f}")
    print("----------------------------------------------------------")

def get_args():
    parser = argparse.ArgumentParser()

    # ----------------ModelConfig-----------------
    for name in model_defaults:
        parser.add_argument(f"--{name}", type=type(model_defaults[name]), default=argparse.SUPPRESS)

    # ----------------OptimConfig-----------------
    for name in optim_defaults:
        parser.add_argument(f"--{name}", type=type(optim_defaults[name]), default=argparse.SUPPRESS)

    # ----------------ExperimentConfig-----------------
    for name in experiment_defaults:
        parser.add_argument(f"--{name}", type=type(experiment_defaults[name]), default=argparse.SUPPRESS)

    # ----------------Other Config-----------------
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--mix_precision", action="store_true")
    parser.add_argument("--model_size", type=str, default=None)
    parser.add_argument("--memory_profile", action="store_true")
    parser.add_argument("--compile", action="store_true")


    args = parser.parse_args()

    return args


def get_config(args):
    model_kwargs = {k: v for k, v in vars(args).items() if k in model_defaults}
    if args.model_size is not None:
        model_param = MODEL_SIZE[args.model_size]
        model_kwargs["d_model"] = model_param["d_model"]
        model_kwargs["d_ff"] = model_param["d_ff"]
        model_kwargs["num_layers"] = model_param["num_layers"]
        model_kwargs["num_heads"] = model_param["num_heads"]
    model_config = ModelConfig(**model_kwargs)
    
    optim_kwargs = {k: v for k, v in vars(args).items() if k in optim_defaults}
    optim_config = OptimConfig(**optim_kwargs)

    experiment_kwargs = {k: v for k, v in vars(args).items() if k in experiment_defaults}
    experiment_config = ExperimentConfig(**experiment_kwargs)

    config = Config(
        model=model_config,
        optim=optim_config,
        experiment=experiment_config,
    )
    return config


def run_sweep(args, autocast_ctx, memory_profile):

    for m in MODEL_SIZE:
        args.model_size = m
        cfg = get_config(args)
        
        times = run_model(cfg, autocast_ctx, memory_profile, args.compile)
        evaluate_res(cfg, times)


if __name__ == "__main__":
    args = get_args()
    cfg = get_config(args)

    if cfg.experiment.device == "cuda" and args.mix_precision:
        autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    else:
        autocast_ctx = nullcontext()

    if args.sweep:
        run_sweep(args, autocast_ctx, args.memory_profile)

    else:
        times = run_model(cfg, autocast_ctx, args.memory_profile, args.compile)
        evaluate_res(cfg, times)