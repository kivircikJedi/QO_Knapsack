
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from itertools import product

from Knapsack_Instance       import create_BinaryKnapsack_instance, create_BinaryKnapsack_instance_capacity
from Knapsack_Solver         import solve_binary_knapsack_gurobi
from Knapsack_QAOA_standard  import solve_binary_knapsack_QAOA_standard
from Knapsack_QAOA_Warmstart import solve_binary_knapsack_QAOA_warm_started
from Knapsack_Run_Limits     import run_with_limits

# ═══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT B: QAOA DEPTH ANALYSIS CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

# Single medium instance
INSTANCES = [(10, 20, 1)]  # n=10, max_weight=20, seed=1

NUM_SHOTS       = 1024
EPSILON         = 0.05
PLOT            = False
TIME_LIMIT_S    = 180
MEMORY_LIMIT_MB = 4096

# --- Algorithm selection: Only QAOA variants ---
RUN_GUROBI    = True
RUN_QAOA      = True
RUN_QAOA_WS   = True

# --- Per-loop checkpoints ---
PROGRESS_CSV  = "Results/Experiment_B/results_experiment_b_progress.csv"
INSTANCES_CSV = "Results/Experiment_B/instances_experiment_b.csv"
RESULTS_CSV   = "Results/Experiment_B/results_experiment_b_all_methods.csv"

# ── Per-method parameter grids (VARIABLE depths) ─────────────────────────────

QAOA_PARAMS = {
    "p": [1, 2, 3],                  # Depths: shallow → deep
    "maxiter": [50, 100, 150],       # Iterations scale with depth
}

QAOA_WS_PARAMS = {
    "p": [1, 2, 3],                  # Depths: shallow → deep
    "maxiter": [50, 100, 150],       # Iterations scale with depth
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

def run_qaoa(n, mw, seed, values, weights, capacity, optimal_profit):
    results = []
    print("\n" + "█" * 65)
    print(f"  QAOA (STANDARD) — n={n}, depth sweep")
    print("█" * 65)
    for params in _param_combinations(QAOA_PARAMS):
        print(f"\n  p={params['p']}  maxiter={params['maxiter']}")
        try:
            outcome = _run_limited(
                solve_binary_knapsack_QAOA_standard,
                values, weights, capacity,
                p=params["p"],
                maxiter=params["maxiter"],
                use_noise=False,
                optimal_value=optimal_profit,
                epsilon=EPSILON,
                num_shots=NUM_SHOTS,
                plot=PLOT,
            )
            if outcome["status"] != "ok":
                row = _base_row(n, mw, seed, "QAOA", params)
                row.update(_failure_row(optimal_profit, outcome["error"]))
                results.append(row)
                _checkpoint_result(row, values, weights, capacity)
                print(f"    FAILED: {outcome['error']}")
                continue
            sel, profit, weight, metrics = outcome["result"]
            row = _base_row(n, mw, seed, "QAOA", params)
            row.update(_metrics_row(metrics, profit, weight, capacity, optimal_profit))
            results.append(row)
            _checkpoint_result(row, values, weights, capacity)
            print(f"    profit={profit}  AR={row['approx_ratio']:.3f}  TTS={row['time_to_solution_s']:.2f}s" if row['time_to_solution_s'] else f"    profit={profit}  AR={row['approx_ratio']:.3f}")
        except Exception as e:
            print(f"    FAILED: {e}")
    return pd.DataFrame(results)

def run_qaoa_ws(n, mw, seed, values, weights, capacity, optimal_profit):
    results = []
    print("\n" + "█" * 65)
    print(f"  WARM-STARTED QAOA — n={n}, depth sweep")
    print("█" * 65)
    for params in _param_combinations(QAOA_WS_PARAMS):
        print(f"\n  p={params['p']}  maxiter={params['maxiter']}")
        try:
            outcome = _run_limited(
                solve_binary_knapsack_QAOA_warm_started,
                values, weights, capacity,
                p=params["p"],
                maxiter=params["maxiter"],
                use_noise=False,
                optimal_value=optimal_profit,
                epsilon=EPSILON,
                num_shots=NUM_SHOTS,
                plot=PLOT,
            )
            if outcome["status"] != "ok":
                row = _base_row(n, mw, seed, "WS_QAOA", params)
                row.update(_failure_row(optimal_profit, outcome["error"]))
                results.append(row)
                _checkpoint_result(row, values, weights, capacity)
                print(f"    FAILED: {outcome['error']}")
                continue
            sel, profit, weight, metrics = outcome["result"]
            row = _base_row(n, mw, seed, "WS_QAOA", params)
            row.update(_metrics_row(metrics, profit, weight, capacity, optimal_profit))
            results.append(row)
            _checkpoint_result(row, values, weights, capacity)
            print(f"    profit={profit}  AR={row['approx_ratio']:.3f}  TTS={row['time_to_solution_s']:.2f}s" if row['time_to_solution_s'] else f"    profit={profit}  AR={row['approx_ratio']:.3f}")
        except Exception as e:
            print(f"    FAILED: {e}")
    return pd.DataFrame(results)

def main():
    for checkpoint_file in [PROGRESS_CSV, INSTANCES_CSV]:
        if os.path.exists(checkpoint_file):
            os.remove(checkpoint_file)

    all_dfs = []
    n, mw, seed = INSTANCES[0]

    values, weights, capacity, _ = create_BinaryKnapsack_instance_capacity(
        n, capacity=mw, seed=seed
    )
    _save_instance_snapshot(n, mw, seed, values, weights, capacity)

    # Get Gurobi optimum
    print("\n" + "=" * 65)
    print(f"  Computing Gurobi optimum for n={n}")
    print("=" * 65)
    outcome = _run_limited(solve_binary_knapsack_gurobi, values, weights, capacity)
    if outcome["status"] == "ok":
        _, optimal_profit, _ = outcome["result"]
        print(f"  Optimal profit = {optimal_profit}")
    else:
        optimal_profit = int(np.sum(values))
        print(f"  Fallback upper bound = {optimal_profit}")

    if RUN_QAOA:
        df_qaoa = run_qaoa(n, mw, seed, values, weights, capacity, optimal_profit)
        if not df_qaoa.empty:
            all_dfs.append(df_qaoa)

    if RUN_QAOA_WS:
        df_qaoa_ws = run_qaoa_ws(n, mw, seed, values, weights, capacity, optimal_profit)
        if not df_qaoa_ws.empty:
            all_dfs.append(df_qaoa_ws)

    if all_dfs:
        df_all = pd.concat(all_dfs, ignore_index=True)
        df_all.to_csv(RESULTS_CSV, index=False)
        print(f"\n[Saved] {RESULTS_CSV}")
        print("\n" + df_all.to_string(index=False))

        # Simple visualization
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for algo, ax in zip(["QAOA", "WS_QAOA"], axes):
            sub = df_all[df_all["solver"] == algo]
            ax.plot(sub["param_p"], sub["approx_ratio"], marker='o', label="Approximation Ratio")
            ax.set_xlabel("Circuit Depth (p)")
            ax.set_ylabel("Approximation Ratio")
            ax.set_title(f"{algo} — Convergence with Depth")
            ax.grid(True, alpha=0.3)
            ax.legend()
        plt.tight_layout()
        plt.savefig("Plots/Experiment_B/results_experiment_b_convergence.png", dpi=300, bbox_inches="tight")
        print("[Saved] Plots/Experiment_B/results_experiment_b_convergence.png")

if __name__ == "__main__":
    main()
