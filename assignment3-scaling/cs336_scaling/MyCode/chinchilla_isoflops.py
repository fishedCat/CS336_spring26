from pathlib import Path
import json
from dataclasses import dataclass
from typing import Dict
import numpy as np
import matplotlib.pyplot as plt

@dataclass(frozen=True)
class Run:
    parameters: float       # N
    compute_budget: float   # C
    final_loss: float       # L

def fit_power_law(x, y):
    x_log = np.log(x)
    y_log = np.log(y)
    a, k_log = np.polyfit(x_log, y_log, deg=1)
    k = float(np.exp(k_log))
    return k, float(a)

def plot_scaling(
    x_points: np.ndarray,
    y_points: np.ndarray,
    k: float,
    a: float,
    out_path: Path,
    title: str,
    y_label: str,
    x_min: float,
    x_max: float
):
    xs = np.logspace(np.log10(x_min), np.log10(x_max), 300)
    ys = k * (xs ** a)

    plt.figure()
    plt.loglog(x_points, y_points, marker="o", linestyle="None", label="opt points")
    plt.loglog(xs, ys, linestyle="-", label=f"fit: y = {k:.3g} * C^{a:.3f}")
    plt.xlabel("Compute budget C (FLOPs)")
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

if __name__ == "__main__":
    data_path = Path("data/isoflops_curves.json")
    data = json.loads(data_path.read_text())

    best_run: Dict[float, Run] = {}
    for r in data:
        param = r["parameters"]
        budget = r["compute_budget"]
        loss = r["final_loss"]

        if budget in best_run and best_run[budget].final_loss < loss:
            continue

        # r是json读出来的dict！不是Run对象！
        # best_run[budget] = r
        best_run[budget] = Run(parameters=param, compute_budget=budget, final_loss=loss)

    budgets = np.array(list(best_run.keys()), dtype=np.float64)
    n_opt = np.array([run.parameters for run in best_run.values()], dtype=np.float64)
    d_opt = budgets / (6.0 * n_opt)

    k_N, a_N = fit_power_law(budgets, n_opt)
    k_D, a_D = fit_power_law(budgets, d_opt)

    targets = np.array([1e23, 1e24], dtype=np.float64)
    pred_N = k_N * (targets ** a_N)
    pred_D = k_D * (targets ** a_D)

    print("=== chinchilla IsoFLOPs ===")

    print(f"N_opt(C) = {k_N:.6g} * C^{a_N:.6f}")
    print(f"D_opt(C) = {k_D:.6g} * C^{a_D:.6f}")

    for C, Np, Dp in zip(targets, pred_N, pred_D):
        print(f"C={C:.1e}:  N_opt≈{Np:.3e} params,  D_opt≈{Dp:.3e} tokens")


    x_min = float(min(budgets.min(), 1e16))
    x_max = 1e24

    plot_scaling(
        x_points=budgets,
        y_points=n_opt,
        k=k_N,
        a=a_N,
        out_path= Path("data/n_opt_vs_compute.png"),
        title="Compute-optimal model size (IsoFLOPs)",
        y_label="N_opt (parameters)",
        x_min=x_min,
        x_max=x_max,
    )
    plot_scaling(
        x_points=budgets,
        y_points=d_opt,
        k=k_D,
        a=a_D,
        out_path= Path("data/d_opt_vs_compute.png"),
        title="Compute-optimal dataset size (IsoFLOPs)",
        y_label="D_opt (tokens)",
        x_min=x_min,
        x_max=x_max,
    )