
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import gc
import traceback
from itertools import product

from Knapsack_Instance       import create_BinaryKnapsack_instance, create_BinaryKnapsack_instance_capacity
from Knapsack_Solver         import solve_binary_knapsack_gurobi
from Knapsack_Binary_Grover  import solve_bkp_pure_grover
from Knapsack_QAOA_standard  import solve_binary_knapsack_QAOA_standard
from Knapsack_QAOA_Warmstart import solve_binary_knapsack_QAOA_warm_started
from Knapsack_Annealing      import solve_binary_knapsack_annealing
from Knapsack_Run_Limits     import run_with_limits

# ═══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT A: SCALABILITY CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

# Increasing problem sizes: n = 5, 8, 12, 15
INSTANCES = []
for n in [5, 8, 12]:
    for c in [5, 20]:  # Only 1 max_weight to keep capacity reasonable
        for seed in range(10):  # 2 seeds per size
            INSTANCES.append((n, c, seed))  # max_weight = 20 for reasonable capacity

NUM_SHOTS       = 1024
EPSILON         = 0.05
PLOT            = False
TIME_LIMIT_S    = 300
MEMORY_LIMIT_MB = 8192

# --- Algorithm selection: Run all 4 ---
RUN_GUROBI    = True
RUN_GROVER    = True
RUN_QAOA      = True
RUN_QAOA_WS   = True
RUN_ANNEALING = True

# --- Per-loop checkpoints ---
PROGRESS_CSV  = "Results/Experiment_A/results_experiment_a_progress.csv"
INSTANCES_CSV = "Results/Experiment_A/instances_experiment_a.csv"
RESULTS_CSV   = "Results/Experiment_A/results_experiment_a_all_methods.csv"

# ── Per-method parameter grids (LOCKED for fairness) ─────────────────────────────

GROVER_PARAMS = {
    "num_shots": [NUM_SHOTS],
}

QAOA_PARAMS = {
    "p": [1],           # Locked to p=1
    "maxiter": [50],    # Locked to maxiter=50
}

QAOA_WS_PARAMS = {
    "p": [1],           # Locked to p=1
    "maxiter": [50],    # Locked to maxiter=50
}

ANNEALING_PARAMS = {
    "num_reads": [NUM_SHOTS],
}

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS (shared from main experiment structure)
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

def _cleanup_memory():
    """Force garbage collection to free up memory between runs."""
    gc.collect()
    plt.close('all')  # Close all matplotlib figures

def _safe_run_with_retry(solver_func, *args, max_retries=2, **kwargs):
    """
    Safely run a solver with automatic retry on memory errors.
    Returns outcome dict with status 'ok' or error details.
    """
    for attempt in range(max_retries):
        try:
            _cleanup_memory()
            outcome = solver_func(*args, **kwargs)
            return outcome
        except MemoryError as e:
            error_msg = f"MemoryError on attempt {attempt+1}/{max_retries}: {str(e)}"
            print(f"    {error_msg}")
            _cleanup_memory()
            if attempt < max_retries - 1:
                print(f"    Retrying after cleanup...")
                continue
            return {"status": "failed", "error": error_msg, "result": None}
        except Exception as e:
            error_msg = f"Exception: {type(e).__name__}: {str(e)}"
            print(f"    {error_msg}")
            traceback.print_exc()
            return {"status": "failed", "error": error_msg, "result": None}
    return {"status": "failed", "error": "Max retries exceeded", "result": None}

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

def _get_instance_optima():
    optima = {}
    print("\n" + "=" * 65)
    print("  Pre-computing Gurobi optima for all instances...")
    print("=" * 65)
    for (n, mw, seed) in INSTANCES:
        try:
            _cleanup_memory()
            values, weights, capacity, _ = create_BinaryKnapsack_instance_capacity(
                n, capacity=mw, seed=seed
            )
            _save_instance_snapshot(n, mw, seed, values, weights, capacity)
            outcome = _run_limited(solve_binary_knapsack_gurobi, values, weights, capacity)
            if outcome["status"] == "ok":
                _, profit, _ = outcome["result"]
                optima[(n, mw, seed)] = profit
                print(f"  n={n}  max_weight={mw}  seed={seed}  → optimal profit = {profit}")
                continue
            fallback_profit = int(np.sum(values))
            optima[(n, mw, seed)] = fallback_profit
            print(
                f"  n={n}  max_weight={mw}  seed={seed}  → "
                f"fallback upper bound = {fallback_profit} ({outcome['error']})"
            )
        except Exception as e:
            # Use sum of values as upper bound if Gurobi fails
            try:
                values, weights, capacity, _ = create_BinaryKnapsack_instance_capacity(
                    n, capacity=mw, seed=seed
                )
                fallback_profit = int(np.sum(values))
            except:
                fallback_profit = 1000  # Absolute fallback
            optima[(n, mw, seed)] = fallback_profit
            print(f"  n={n}  max_weight={mw}  seed={seed}  → ERROR: {e}, using fallback = {fallback_profit}")
    return optima

def run_grover(optima):
    results = []
    print("\n" + "█" * 65)
    print("  GROVER BINARY SEARCH")
    print("█" * 65)
    for (n, mw, seed) in INSTANCES:
        values, weights, capacity, _ = create_BinaryKnapsack_instance_capacity(
            n, capacity=mw, seed=seed
        )
        _opt = optima[(n, mw, seed)]
        for params in _param_combinations(GROVER_PARAMS):
            print(f"\n  n={n} seed={seed} max_weight={mw}")
            try:
                _cleanup_memory()  # Clean before each run
                outcome = _safe_run_with_retry(
                    _run_limited,
                    solve_bkp_pure_grover,
                    values, weights, capacity,
                    num_shots=params["num_shots"],
                    optimal_value=_opt,
                    epsilon=EPSILON,
                    plot=PLOT,
                )
                if outcome["status"] != "ok":
                    row = _base_row(n, mw, seed, "Grover", params)
                    row.update(_failure_row(_opt, outcome["error"]))
                    results.append(row)
                    _checkpoint_result(row, values, weights, capacity)
                    print(f"    FAILED: {outcome['error']}")
                    _cleanup_memory()  # Clean after failure
                    continue
                sel, profit, weight, metrics = outcome["result"]
                row = _base_row(n, mw, seed, "Grover", params)
                row.update(_metrics_row(metrics, profit, weight, capacity, _opt))
                results.append(row)
                _checkpoint_result(row, values, weights, capacity)
                print(f"    profit={profit}  AR={row['approx_ratio']:.3f}  t={row['total_runtime_s']:.2f}s")
                _cleanup_memory()  # Clean after success
            except Exception as e:
                error_msg = f"Unexpected error: {type(e).__name__}: {str(e)}"
                print(f"    FAILED: {error_msg}")
                row = _base_row(n, mw, seed, "Grover", params)
                row.update(_failure_row(_opt, error_msg))
                results.append(row)
                _checkpoint_result(row, values, weights, capacity)
                _cleanup_memory()  # Always clean up
    return pd.DataFrame(results)

def run_qaoa(optima):
    results = []
    print("\n" + "█" * 65)
    print("  QAOA (p=1, maxiter=50 — LOCKED FOR FAIRNESS)")
    print("█" * 65)
    for (n, mw, seed) in INSTANCES:
        values, weights, capacity, _ = create_BinaryKnapsack_instance_capacity(
            n, capacity=mw, seed=seed
        )
        _opt = optima[(n, mw, seed)]
        for params in _param_combinations(QAOA_PARAMS):
            print(f"\n  n={n} seed={seed} max_weight={mw}")
            try:
                _cleanup_memory()  # Clean before each run
                outcome = _safe_run_with_retry(
                    _run_limited,
                    solve_binary_knapsack_QAOA_standard,
                    values, weights, capacity,
                    p=params["p"],
                    maxiter=params["maxiter"],
                    use_noise=False,
                    optimal_value=_opt,
                    epsilon=EPSILON,
                    num_shots=NUM_SHOTS,
                    plot=PLOT,
                )
                if outcome["status"] != "ok":
                    row = _base_row(n, mw, seed, "QAOA", params)
                    row.update(_failure_row(_opt, outcome["error"]))
                    results.append(row)
                    _checkpoint_result(row, values, weights, capacity)
                    print(f"    FAILED: {outcome['error']}")
                    _cleanup_memory()  # Clean after failure
                    continue
                sel, profit, weight, metrics, eval_counts, energy_history = outcome["result"]
                row = _base_row(n, mw, seed, "QAOA", params)
                row.update(_metrics_row(metrics, profit, weight, capacity, _opt))
                # Add convergence data as string columns
                row["eval_counts"] = str(list(eval_counts))
                row["energy_history"] = str(list(energy_history))
                results.append(row)
                _checkpoint_result(row, values, weights, capacity)
                
                # Save convergence data as CSV (with error handling)
                try:
                    csv_name = f"Plots/Experiment_A/qaoa_n{n}_mw{mw}_seed{seed}_p{params['p']}_maxiter{params['maxiter']}.csv"
                    pd.DataFrame({'eval_count': eval_counts, 'energy': energy_history}).to_csv(csv_name, index=False)
                    # Plot convergence
                    plt.figure()
                    plt.plot(eval_counts, energy_history, marker='o')
                    plt.xlabel('Eval Count')
                    plt.ylabel('Energy')
                    plt.title(f"QAOA Convergence n={n} seed={seed} p={params['p']}")
                    plt.grid(True)
                    plot_name = f"Plots/Experiment_A/qaoa_n{n}_mw{mw}_seed{seed}_p{params['p']}_maxiter{params['maxiter']}.png"
                    plt.savefig(plot_name)
                    plt.close()
                    print(f"    profit={profit}  AR={row['approx_ratio']:.3f}  t={row['total_runtime_s']:.2f}s  [convergence saved]")
                except Exception as plot_err:
                    print(f"    profit={profit}  AR={row['approx_ratio']:.3f}  t={row['total_runtime_s']:.2f}s  [plot failed: {plot_err}]")
                    plt.close('all')
                
                _cleanup_memory()  # Clean after success
            except Exception as e:
                error_msg = f"Unexpected error: {type(e).__name__}: {str(e)}"
                print(f"    FAILED: {error_msg}")
                row = _base_row(n, mw, seed, "QAOA", params)
                row.update(_failure_row(_opt, error_msg))
                results.append(row)
                _checkpoint_result(row, values, weights, capacity)
                _cleanup_memory()  # Always clean up
    return pd.DataFrame(results)

def run_qaoa_ws(optima):
    results = []
    print("\n" + "█" * 65)
    print("  WARM-STARTED QAOA (p=1, maxiter=50 — LOCKED FOR FAIRNESS)")
    print("█" * 65)
    for (n, mw, seed) in INSTANCES:
        values, weights, capacity, _ = create_BinaryKnapsack_instance_capacity(
            n, capacity=mw, seed=seed
        )
        _opt = optima[(n, mw, seed)]
        for params in _param_combinations(QAOA_WS_PARAMS):
            print(f"\n  n={n} seed={seed} max_weight={mw}")
            try:
                _cleanup_memory()  # Clean before each run
                outcome = _safe_run_with_retry(
                    _run_limited,
                    solve_binary_knapsack_QAOA_warm_started,
                    values, weights, capacity,
                    p=params["p"],
                    maxiter=params["maxiter"],
                    use_noise=False,
                    optimal_value=_opt,
                    epsilon=EPSILON,
                    num_shots=NUM_SHOTS,
                    plot=PLOT,
                )
                if outcome["status"] != "ok":
                    row = _base_row(n, mw, seed, "WS_QAOA", params)
                    row.update(_failure_row(_opt, outcome["error"]))
                    results.append(row)
                    _checkpoint_result(row, values, weights, capacity)
                    print(f"    FAILED: {outcome['error']}")
                    _cleanup_memory()  # Clean after failure
                    continue
                sel, profit, weight, metrics, eval_counts, energy_history = outcome["result"]
                row = _base_row(n, mw, seed, "WS_QAOA", params)
                row.update(_metrics_row(metrics, profit, weight, capacity, _opt))
                # Add convergence data as string columns
                row["eval_counts"] = str(list(eval_counts))
                row["energy_history"] = str(list(energy_history))
                results.append(row)
                _checkpoint_result(row, values, weights, capacity)
                
                # Save convergence data as CSV (with error handling)
                try:
                    csv_name = f"Plots/Experiment_A/wsqaoa_n{n}_mw{mw}_seed{seed}_p{params['p']}_maxiter{params['maxiter']}.csv"
                    pd.DataFrame({'eval_count': eval_counts, 'energy': energy_history}).to_csv(csv_name, index=False)
                    # Plot convergence
                    plt.figure()
                    plt.plot(eval_counts, energy_history, marker='o', color='orange')
                    plt.xlabel('Eval Count')
                    plt.ylabel('Energy')
                    plt.title(f"WS-QAOA Convergence n={n} seed={seed} p={params['p']}")
                    plt.grid(True)
                    plot_name = f"Plots/Experiment_A/wsqaoa_n{n}_mw{mw}_seed{seed}_p{params['p']}_maxiter{params['maxiter']}.png"
                    plt.savefig(plot_name)
                    plt.close()
                    print(f"    profit={profit}  AR={row['approx_ratio']:.3f}  t={row['total_runtime_s']:.2f}s  [convergence saved]")
                except Exception as plot_err:
                    print(f"    profit={profit}  AR={row['approx_ratio']:.3f}  t={row['total_runtime_s']:.2f}s  [plot failed: {plot_err}]")
                    plt.close('all')
                
                _cleanup_memory()  # Clean after success
            except Exception as e:
                error_msg = f"Unexpected error: {type(e).__name__}: {str(e)}"
                print(f"    FAILED: {error_msg}")
                row = _base_row(n, mw, seed, "WS_QAOA", params)
                row.update(_failure_row(_opt, error_msg))
                results.append(row)
                _checkpoint_result(row, values, weights, capacity)
                _cleanup_memory()  # Always clean up
    return pd.DataFrame(results)

def run_annealing(optima):
    results = []
    print("\n" + "█" * 65)
    print("  SIMULATED ANNEALING")
    print("█" * 65)
    for (n, mw, seed) in INSTANCES:
        values, weights, capacity, _ = create_BinaryKnapsack_instance_capacity(
            n, capacity=mw, seed=seed
        )
        _opt = optima[(n, mw, seed)]
        for params in _param_combinations(ANNEALING_PARAMS):
            print(f"\n  n={n} seed={seed} max_weight={mw}")
            try:
                _cleanup_memory()  # Clean before each run
                outcome = _safe_run_with_retry(
                    _run_limited,
                    solve_binary_knapsack_annealing,
                    values, weights, capacity,
                    num_reads=params["num_reads"],
                    sampler_type='simulated',
                    optimal_value=_opt,
                    epsilon=EPSILON,
                    plot=PLOT,
                )
                if outcome["status"] != "ok":
                    row = _base_row(n, mw, seed, "Annealing", params)
                    row.update(_failure_row(_opt, outcome["error"]))
                    results.append(row)
                    _checkpoint_result(row, values, weights, capacity)
                    print(f"    FAILED: {outcome['error']}")
                    _cleanup_memory()  # Clean after failure
                    continue
                sel, profit, weight, metrics = outcome["result"]
                row = _base_row(n, mw, seed, "Annealing", params)
                row.update(_metrics_row(metrics, profit, weight, capacity, _opt))
                results.append(row)
                _checkpoint_result(row, values, weights, capacity)
                print(f"    profit={profit}  AR={row['approx_ratio']:.3f}  t={row['total_runtime_s']:.2f}s")
                _cleanup_memory()  # Clean after success
            except Exception as e:
                error_msg = f"Unexpected error: {type(e).__name__}: {str(e)}"
                print(f"    FAILED: {error_msg}")
                row = _base_row(n, mw, seed, "Annealing", params)
                row.update(_failure_row(_opt, error_msg))
                results.append(row)
                _checkpoint_result(row, values, weights, capacity)
                _cleanup_memory()  # Always clean up
    return pd.DataFrame(results)

def main():
    try:
        print("=" * 65)
        print("  EXPERIMENT A: ALGORITHM SCALABILITY")
        print("  Enhanced with robust error handling and memory management")
        print("=" * 65)
        
        for checkpoint_file in [PROGRESS_CSV, INSTANCES_CSV]:
            if os.path.exists(checkpoint_file):
                os.remove(checkpoint_file)

        optima = _get_instance_optima()
        all_dfs = []

        if RUN_GUROBI:
            print("\n" + "█" * 65)
            print("  GUROBI (CLASSICAL REFERENCE)")
            print("█" * 65)
            gurobi_results = []
            for (n, mw, seed) in INSTANCES:
                values, weights, capacity, _ = create_BinaryKnapsack_instance_capacity(
                    n, capacity=mw, seed=seed
                )
                print(f"\n  n={n} seed={seed} max_weight={mw}")
                try:
                    _cleanup_memory()
                    outcome = _run_limited(solve_binary_knapsack_gurobi, values, weights, capacity)
                    if outcome["status"] == "ok":
                        sel, profit, weight = outcome["result"]
                        row = _base_row(n, mw, seed, "Gurobi", {})
                        row.update({
                            "profit": profit,
                            "weight": weight,
                            "feasible": int(weight <= capacity),
                            "optimal_profit": profit,
                            "approx_ratio": 1.0,
                            "success_prob": None,
                            "feasible_shots": None,
                            "successful_shots": None,
                            "total_shots": None,
                            "total_runtime_s": None,
                            "quantum_runtime_s": None,
                            "time_to_solution_s": None,
                            "status": "ok",
                            "error": None,
                            "limit_timeout_s": TIME_LIMIT_S,
                            "limit_memory_mb": MEMORY_LIMIT_MB,
                        })
                        gurobi_results.append(row)
                        _checkpoint_result(row, values, weights, capacity)
                        print(f"    profit={profit}")
                    else:
                        print(f"    FAILED: {outcome['error']}")
                    _cleanup_memory()
                except Exception as e:
                    error_msg = f"Gurobi error: {type(e).__name__}: {str(e)}"
                    print(f"    FAILED: {error_msg}")
                    _cleanup_memory()
            df_gurobi = pd.DataFrame(gurobi_results)
            if not df_gurobi.empty:
                all_dfs.append(df_gurobi)

        if RUN_GROVER:
            try:
                df_grover = run_grover(optima)
                if not df_grover.empty:
                    all_dfs.append(df_grover)
            except Exception as e:
                print(f"\n!!! Grover experiment failed: {e}")
                traceback.print_exc()

        if RUN_QAOA:
            try:
                df_qaoa = run_qaoa(optima)
                if not df_qaoa.empty:
                    all_dfs.append(df_qaoa)
            except Exception as e:
                print(f"\n!!! QAOA experiment failed: {e}")
                traceback.print_exc()

        if RUN_QAOA_WS:
            try:
                df_qaoa_ws = run_qaoa_ws(optima)
                if not df_qaoa_ws.empty:
                    all_dfs.append(df_qaoa_ws)
            except Exception as e:
                print(f"\n!!! WS-QAOA experiment failed: {e}")
                traceback.print_exc()

        if RUN_ANNEALING:
            try:
                df_annealing = run_annealing(optima)
                if not df_annealing.empty:
                    all_dfs.append(df_annealing)
            except Exception as e:
                print(f"\n!!! Annealing experiment failed: {e}")
                traceback.print_exc()

        if all_dfs:
            df_all = pd.concat(all_dfs, ignore_index=True)
            df_all.to_csv(RESULTS_CSV, index=False)
            print(f"\n[Saved] {RESULTS_CSV}")
            print("\n" + df_all.to_string(index=False))
        else:
            print("\n!!! No results collected from any algorithm")
        
        print("\n" + "=" * 65)
        print("  EXPERIMENT A COMPLETED")
        print("=" * 65)
        
    except Exception as e:
        print(f"\n\n!!! CRITICAL ERROR IN MAIN: {type(e).__name__}: {str(e)}")
        traceback.print_exc()
        print("\nExperiment terminated, but partial results may be saved in progress file.")
    finally:
        _cleanup_memory()
        print("\nCleanup completed.")

if __name__ == "__main__":
    main()
