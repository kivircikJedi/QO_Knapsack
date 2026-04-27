
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from itertools import product

from Knapsack_Instance       import create_BinaryKnapsack_instance, create_BinaryKnapsack_instance_capacity
from Knapsack_Annealing      import solve_binary_knapsack_annealing
from Knapsack_Run_Limits     import run_with_limits
from Knapsack_Metrics        import _plot_convergence

# ═══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT C: CLASSICAL SUPREMACY CHECK CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

INSTANCES = []
for n in [10,20,50,100]:
    for seed in range(10):  
        INSTANCES.append((n, 100, seed))  

NUM_SHOTS       = 1024
EPSILON         = 0.05
PLOT            = False
TIME_LIMIT_S    = 300  # Longer timeout for large problems
MEMORY_LIMIT_MB = 8192  # More memory for large state spaces

# --- Algorithm selection: ONLY ANNEALING ---
RUN_ANNEALING = True

# --- Per-loop checkpoints ---
PROGRESS_CSV  = "Results/Experiment_C/results_experiment_c_progress.csv"
INSTANCES_CSV = "Results/Experiment_C/instances_experiment_c.csv"
RESULTS_CSV   = "Results/Experiment_C/results_experiment_c_annealing.csv"
ENERGY_HISTORY_DIR = "Plots/Experiment_C/energy_history"

ANNEALING_PARAMS = {
    "num_reads": [100,200,500,1000],  # More reads for larger problems
}

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _param_combinations(grid: dict):
    keys   = list(grid.keys())
    values = list(grid.values())
    for combo in product(*values):
        yield dict(zip(keys, combo))

def _base_row(n, max_weight, seed, solver, params: dict):
    row = {"n": n, "max_weight": max_weight, "seed": seed, "solver": solver}
    row.update({f"param_{k}": v for k, v in params.items()})
    return row

def _metrics_row(metrics, profit, weight, capacity, optimal_profit):
    return {
        "profit"            : profit,
        "weight"            : weight,
        "feasible"          : int(weight <= capacity),
        "optimal_profit"    : optimal_profit,
        "approx_ratio"      : metrics.get("approximation_ratio",  None),
        "success_prob"      : metrics.get("success_probability",  None),
        "feasible_shots"    : metrics.get("num_feasible_shots",   None),
        "successful_shots"  : metrics.get("num_successful_shots", None),
        "total_shots"       : metrics.get("total_shots",          None),
        "total_runtime_s"   : metrics.get("total_runtime_s",      None),
        "quantum_runtime_s" : metrics.get("quantum_runtime_s",    None),
        "time_to_solution_s": metrics.get("time_to_solution_s",   None),
        "status"            : "ok",
        "error"             : None,
        "limit_timeout_s"   : TIME_LIMIT_S,
        "limit_memory_mb"   : MEMORY_LIMIT_MB,
    }

def _failure_row(optimal_profit, error_message):
    return {
        "profit"            : None,
        "weight"            : None,
        "feasible"          : None,
        "optimal_profit"    : optimal_profit,
        "approx_ratio"      : None,
        "success_prob"      : None,
        "feasible_shots"    : None,
        "successful_shots"  : None,
        "total_shots"       : None,
        "total_runtime_s"   : None,
        "quantum_runtime_s" : None,
        "time_to_solution_s": None,
        "status"            : "failed",
        "error"             : error_message,
        "limit_timeout_s"   : TIME_LIMIT_S,
        "limit_memory_mb"   : MEMORY_LIMIT_MB,
    }

def _run_limited(solver, *args, **kwargs):
    return run_with_limits(
        solver,
        args=args,
        kwargs=kwargs,
        timeout_s=TIME_LIMIT_S,
        memory_limit_mb=MEMORY_LIMIT_MB,
    )

def _append_csv_row(file_path, row_dict):
    row_df = pd.DataFrame([row_dict])
    write_header = not os.path.exists(file_path)
    row_df.to_csv(file_path, mode="a", index=False, header=write_header)

def _checkpoint_result(row, values, weights, capacity):
    out = dict(row)
    out["instance_values"] = list(map(int, values))
    out["instance_weights"] = list(map(int, weights))
    out["instance_capacity"] = int(capacity)
    _append_csv_row(PROGRESS_CSV, out)

def _save_instance_snapshot(n, mw, seed, values, weights, capacity):
    _append_csv_row(
        INSTANCES_CSV,
        {
            "n": n,
            "max_weight": mw,
            "seed": seed,
            "values": list(map(int, values)),
            "weights": list(map(int, weights)),
            "capacity": int(capacity),
        },
    )

def _save_energy_history(n, mw, seed, num_reads, eval_counts, energy_history):
    """Save energy history to CSV file for later analysis/plotting."""
    os.makedirs(ENERGY_HISTORY_DIR, exist_ok=True)
    filename = os.path.join(
        ENERGY_HISTORY_DIR,
        f"annealing_energy_n{n}_mw{mw}_seed{seed}_nr{num_reads}.csv"
    )
    df = pd.DataFrame({
        "eval_count": eval_counts,
        "best_energy": energy_history,
    })
    df.to_csv(filename, index=False)
    return filename

def run_annealing():
    results = []
    print("\n" + "█" * 65)
    print("  SIMULATED ANNEALING ON LARGE INSTANCES")
    print("  WARNING: Classical simulators hit exponential wall here!")
    print("█" * 65)

    for (n, mw, seed) in INSTANCES:
        values, weights, capacity, _ = create_BinaryKnapsack_instance_capacity(
            n, capacity=mw, seed=seed
        )
        _save_instance_snapshot(n, mw, seed, values, weights, capacity)

        # Use greedy upper bound since brute-force/Gurobi is too slow
        optimal_profit = int(np.sum(values))
        print(f"\n  n={n} seed={seed} | Upper bound profit = {optimal_profit}")

        for params in _param_combinations(ANNEALING_PARAMS):
            print(f"    Running annealing... (timeout={TIME_LIMIT_S}s)")
            try:
                outcome = _run_limited(
                    solve_binary_knapsack_annealing,
                    values, weights, capacity,
                    num_reads=params["num_reads"],
                    sampler_type='simulated',
                    optimal_value=optimal_profit,
                    epsilon=EPSILON,
                    plot=PLOT,
                )
                if outcome["status"] != "ok":
                    row = _base_row(n, mw, seed, "Annealing", params)
                    row.update(_failure_row(optimal_profit, outcome["error"]))
                    results.append(row)
                    _checkpoint_result(row, values, weights, capacity)
                    print(f"    FAILED: {outcome['error']}")
                    continue
                sel, profit, weight, metrics, eval_counts, energy_history = outcome["result"]
                
                # Save energy history
                energy_file = _save_energy_history(
                    n, mw, seed, params["num_reads"], eval_counts, energy_history
                )
                print(f"    Energy history saved: {energy_file}")
                
                # Plot energy convergence
                plot_filename = os.path.join(
                    ENERGY_HISTORY_DIR,
                    f"annealing_energy_n{n}_mw{mw}_seed{seed}_nr{params['num_reads']}.png"
                )
                _plot_convergence(
                    eval_counts, energy_history,
                    title=f"Simulated Annealing Convergence (n={n}, reads={params['num_reads']})",
                    label=f"Best Energy",
                    color="green",
                    filename=plot_filename,
                    show=PLOT,
                )
                print(f"    Energy plot saved: {plot_filename}")
                
                row = _base_row(n, mw, seed, "Annealing", params)
                row.update(_metrics_row(metrics, profit, weight, capacity, optimal_profit))
                results.append(row)
                _checkpoint_result(row, values, weights, capacity)
                print(f"    profit={profit}  AR={row['approx_ratio']:.3f}  t={row['total_runtime_s']:.2f}s")
            except Exception as e:
                print(f"    FAILED: {e}")

    return pd.DataFrame(results)

def main():
    for checkpoint_file in [PROGRESS_CSV, INSTANCES_CSV]:
        if os.path.exists(checkpoint_file):
            os.remove(checkpoint_file)

    print("\n" + "=" * 65)
    print("  EXPERIMENT C: CLASSICAL SUPREMACY CHECK")
    print("=" * 65)

    all_dfs = []

    if RUN_ANNEALING:
        df_annealing = run_annealing()
        if not df_annealing.empty:
            all_dfs.append(df_annealing)

    if all_dfs:
        df_all = pd.concat(all_dfs, ignore_index=True)
        df_all.to_csv(RESULTS_CSV, index=False)
        print(f"\n[Saved] {RESULTS_CSV}")
        print("\n" + df_all.to_string(index=False))

        # Visualization: Approximation vs Problem Size & Runtime
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        ax = axes[0]
        ax.plot(df_all["n"], df_all["approx_ratio"], marker='o', markersize=10, linewidth=2)
        ax.set_xlabel("Problem Size (n)")
        ax.set_ylabel("Approximation Ratio (vs. upper bound)")
        ax.set_title("Classical Annealing Performance Degradation with Size")
        ax.grid(True, alpha=0.3)

        ax = axes[1]
        ax.plot(df_all["n"], df_all["total_runtime_s"], marker='s', markersize=10, linewidth=2, color='red')
        ax.set_xlabel("Problem Size (n)")
        ax.set_ylabel("Total Runtime (seconds)")
        ax.set_title("Runtime Explosion: The Exponential Wall")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig("Plots/Experiment_C/results_experiment_c_supremacy.png", dpi=300, bbox_inches="tight")
        print("[Saved] Plots/Experiment_C/results_experiment_c_supremacy.png")

if __name__ == "__main__":
    main()
