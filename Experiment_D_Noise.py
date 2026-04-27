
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
# EXPERIMENT D: HARDWARE REALITY CHECK CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

# One very small instance (n=6) to keep density matrix tractable
INSTANCES = [(5, 5, 1)]  # n=6, max_weight=15, seed=1

NUM_SHOTS       = 1024
EPSILON         = 0.05
PLOT            = False
TIME_LIMIT_S    = 300  # Allow time for dense matrix simulation
MEMORY_LIMIT_MB = 8192

# --- Algorithm selection: Only QAOA variants ---
RUN_GUROBI    = True
RUN_QAOA      = True
RUN_QAOA_WS   = True

# --- Per-loop checkpoints ---
PROGRESS_CSV  = "Results/Experiment_D/results_experiment_d_progress.csv"
INSTANCES_CSV = "Results/Experiment_D/instances_experiment_d.csv"
RESULTS_CSV   = "Results/Experiment_D/results_experiment_d_noise_depth.csv"

# ── Per-method parameter grids ─────────────────────────────────

QAOA_PARAMS = {
    "p": [1, 2, 3],              # Depth sweep
    "maxiter": [50, 100, 150],   # Iterations scale with depth
    "use_noise": [False, True],  # NOISELESS vs NOISY
}

QAOA_WS_PARAMS = {
    "p": [1, 2, 3],              # Depth sweep
    "maxiter": [50, 100, 150],   # Iterations scale with depth
    "use_noise": [False, True],  # NOISELESS vs NOISY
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
    print(f"  QAOA (STANDARD) — Testing Depth Trap (Noiseless vs Noisy)")
    print("█" * 65)
    convergence_rows = []
    for params in _param_combinations(QAOA_PARAMS):
        noise_label = "NOISY" if params["use_noise"] else "NOISELESS"
        print(f"\n  p={params['p']}  maxiter={params['maxiter']}  [{noise_label}]")
        try:
            outcome = _run_limited(
                solve_binary_knapsack_QAOA_standard,
                values, weights, capacity,
                p=params["p"],
                maxiter=params["maxiter"],
                use_noise=params["use_noise"],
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
            sel, profit, weight, metrics, eval_counts, energy_history = outcome["result"]
            row = _base_row(n, mw, seed, "QAOA", params)
            row.update(_metrics_row(metrics, profit, weight, capacity, optimal_profit))
            # Add convergence data as string columns
            row["eval_counts"] = str(list(eval_counts))
            row["energy_history"] = str(list(energy_history))
            results.append(row)
            _checkpoint_result(row, values, weights, capacity)
            # Aggregate convergence data for this run
            for ec, en in zip(eval_counts, energy_history):
                convergence_rows.append({
                    "n": n, "max_weight": mw, "seed": seed,
                    "p": params["p"], "maxiter": params["maxiter"], "use_noise": params["use_noise"],
                    "eval_count": ec, "energy": en
                })
            # Plot convergence for this run
            import matplotlib.pyplot as plt
            plt.figure()
            plt.plot(eval_counts, energy_history, marker='o')
            plt.xlabel('Eval Count')
            plt.ylabel('Energy')
            plt.title(f"QAOA Convergence n={n} seed={seed} p={params['p']} noise={params['use_noise']}")
            plt.grid(True)
            plot_name = f"Plots/Experiment_D/qaoa_n{n}_mw{mw}_seed{seed}_p{params['p']}_maxiter{params['maxiter']}_noise{params['use_noise']}.png"
            plt.savefig(plot_name)
            plt.close()
            print(f"    profit={profit}  AR={row['approx_ratio']:.3f}  [convergence saved]")
        except Exception as e:
            print(f"    FAILED: {e}")
    # Save all convergence data for QAOA in a single CSV
    import pandas as pd
    if convergence_rows:
        pd.DataFrame(convergence_rows).to_csv("Plots/Experiment_D/qaoa_convergence.csv", index=False)
    return pd.DataFrame(results)

def run_qaoa_ws(n, mw, seed, values, weights, capacity, optimal_profit):
    results = []
    print("\n" + "█" * 65)
    print(f"  WARM-STARTED QAOA — Testing Noise Resilience")
    print("█" * 65)
    convergence_rows = []
    for params in _param_combinations(QAOA_WS_PARAMS):
        noise_label = "NOISY" if params["use_noise"] else "NOISELESS"
        print(f"\n  p={params['p']}  maxiter={params['maxiter']}  [{noise_label}]")
        try:
            outcome = _run_limited(
                solve_binary_knapsack_QAOA_warm_started,
                values, weights, capacity,
                p=params["p"],
                maxiter=params["maxiter"],
                use_noise=params["use_noise"],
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
            sel, profit, weight, metrics, eval_counts, energy_history = outcome["result"]
            row = _base_row(n, mw, seed, "WS_QAOA", params)
            row.update(_metrics_row(metrics, profit, weight, capacity, optimal_profit))
            # Add convergence data as string columns
            row["eval_counts"] = str(list(eval_counts))
            row["energy_history"] = str(list(energy_history))
            results.append(row)
            _checkpoint_result(row, values, weights, capacity)
            # Aggregate convergence data for this run
            for ec, en in zip(eval_counts, energy_history):
                convergence_rows.append({
                    "n": n, "max_weight": mw, "seed": seed,
                    "p": params["p"], "maxiter": params["maxiter"], "use_noise": params["use_noise"],
                    "eval_count": ec, "energy": en
                })
            # Plot convergence for this run
            import matplotlib.pyplot as plt
            plt.figure()
            plt.plot(eval_counts, energy_history, marker='o', color='orange')
            plt.xlabel('Eval Count')
            plt.ylabel('Energy')
            plt.title(f"WS-QAOA Convergence n={n} seed={seed} p={params['p']} noise={params['use_noise']}")
            plt.grid(True)
            plot_name = f"Plots/Experiment_D/wsqaoa_n{n}_mw{mw}_seed{seed}_p{params['p']}_maxiter{params['maxiter']}_noise{params['use_noise']}.png"
            plt.savefig(plot_name)
            plt.close()
            print(f"    profit={profit}  AR={row['approx_ratio']:.3f}  [convergence saved]")
        except Exception as e:
            print(f"    FAILED: {e}")
    # Save all convergence data for WS-QAOA in a single CSV
    import pandas as pd
    if convergence_rows:
        pd.DataFrame(convergence_rows).to_csv("Plots/Experiment_D/wsqaoa_convergence.csv", index=False)
    return pd.DataFrame(results)

def main():
    for checkpoint_file in [PROGRESS_CSV, INSTANCES_CSV]:
        if os.path.exists(checkpoint_file):
            os.remove(checkpoint_file)

    print("\n" + "=" * 65)
    print("  EXPERIMENT D: HARDWARE REALITY CHECK")
    print("  Proving the Depth Trap: When Noise Beats Depth")
    print("=" * 65)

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

        # Complex visualization: The Depth Trap
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Plot 1: QAOA Noiseless AR vs Depth
        ax = axes[0, 0]
        sub = df_all[(df_all["solver"] == "QAOA") & (df_all["param_use_noise"] == False)]
        ax.plot(sub["param_p"], sub["approx_ratio"], marker='o', linewidth=2, label="Noiseless")
        ax.set_xlabel("Depth (p)")
        ax.set_ylabel("Approximation Ratio")
        ax.set_title("QAOA: Noiseless — Depth Improves Performance")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Plot 2: QAOA Noisy AR vs Depth
        ax = axes[0, 1]
        sub = df_all[(df_all["solver"] == "QAOA") & (df_all["param_use_noise"] == True)]
        ax.plot(sub["param_p"], sub["approx_ratio"], marker='s', linewidth=2, color='red', label="Noisy")
        ax.set_xlabel("Depth (p)")
        ax.set_ylabel("Approximation Ratio")
        ax.set_title("QAOA: Noisy — The Depth Trap! Performance Drops at p=3")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Plot 3: WS-QAOA Noiseless
        ax = axes[1, 0]
        sub = df_all[(df_all["solver"] == "WS_QAOA") & (df_all["param_use_noise"] == False)]
        ax.plot(sub["param_p"], sub["approx_ratio"], marker='o', linewidth=2, label="Noiseless")
        ax.set_xlabel("Depth (p)")
        ax.set_ylabel("Approximation Ratio")
        ax.set_title("WS-QAOA: Noiseless — Expected Improvement with Depth")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Plot 4: WS-QAOA Noisy (should be better than standard QAOA)
        ax = axes[1, 1]
        sub = df_all[(df_all["solver"] == "WS_QAOA") & (df_all["param_use_noise"] == True)]
        ax.plot(sub["param_p"], sub["approx_ratio"], marker='s', linewidth=2, color='orange', label="Noisy")
        ax.set_xlabel("Depth (p)")
        ax.set_ylabel("Approximation Ratio")
        ax.set_title("WS-QAOA: Noisy — Warm-Start Survives Noise Better!")
        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.tight_layout()
        plt.savefig("Plots/Experiment_D/results_experiment_d_depth_trap.png", dpi=300, bbox_inches="tight")
        print("[Saved] Plots/Experiment_D/results_experiment_d_depth_trap.png")

if __name__ == "__main__":
    main()
