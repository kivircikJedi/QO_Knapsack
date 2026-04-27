
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from itertools import product

from Knapsack_Instance       import create_BinaryKnapsack_instance
from Knapsack_Solver         import solve_binary_knapsack_gurobi
from Knapsack_Binary_Grover  import solve_bkp_pure_grover
from Knapsack_QAOA_standard  import solve_binary_knapsack_QAOA_standard
from Knapsack_QAOA_Warmstart import solve_binary_knapsack_QAOA_warm_started
from Knapsack_Annealing      import solve_binary_knapsack_annealing
from Knapsack_Run_Limits     import run_with_limits

# ═══════════════════════════════════════════════════════════════════════════════
# SHARED CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

INSTANCES = [
    (4,  5,  1),
    (4,  5,  2),
    # (4,  10, 1),
    # (4,  10, 2),
    # (6,  15, 1),
    # (8,  20, 1),
]

INSTANCES = []
for n in [4, 6]:
    for mw in [5, 10]:
        for seed in range(2):
            INSTANCES.append((n, mw, seed))


NUM_SHOTS = 1024
EPSILON   = 0.05
PLOT      = False   # suppress per-run popups
TIME_LIMIT_S    = 100
MEMORY_LIMIT_MB = 4096

# --- Pick which models to run ---
RUN_GROVER    = True
RUN_QAOA      = False
RUN_QAOA_WS   = True
RUN_ANNEALING = True

# --- Per-loop checkpoints ---
PROGRESS_CSV  = "Results/General/results_progress.csv"
INSTANCES_CSV = "Results/General/instances_used.csv"

# ── Per-method parameter grids ─────────────────────────────────────────────────
# Add / remove values freely — all combinations are tested automatically.

GROVER_PARAMS = {
    # Grover has no tunable params beyond shots (fixed above)
    "num_shots" : [NUM_SHOTS],
}

QAOA_PARAMS = {
    "p"       : [1, 2],          # circuit depth
    "maxiter" : [50, 100],     # COBYLA iterations
}

QAOA_WS_PARAMS = {
    "p"       : [1, 2],
    "maxiter" : [100, 200],
}

ANNEALING_PARAMS = {
    "num_reads" : [NUM_SHOTS],
}

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _param_combinations(grid: dict):
    """Yield all combinations as dicts."""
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
        "fallback_used"     : 0,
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
        "fallback_used"     : 0,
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


def _get_instance_optima():
    """Pre-compute Gurobi optima for all instances once."""
    optima = {}
    print("\n" + "=" * 65)
    print("  Pre-computing Gurobi optima for all instances...")
    print("=" * 65)
    for (n, mw, seed) in INSTANCES:
        values, weights, capacity, _ = create_BinaryKnapsack_instance(
            n, max_weight=mw, seed=seed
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
            f"fallback profit upper bound = {fallback_profit} ({outcome['error']})"
        )
    return optima

# ═══════════════════════════════════════════════════════════════════════════════
# PER-METHOD EXPERIMENT FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def run_grover(optima):
    results = []
    print("\n" + "█" * 65)
    print("  GROVER BINARY SEARCH SWEEP")
    print("█" * 65)

    for (n, mw, seed) in INSTANCES:
        values, weights, capacity, _ = create_BinaryKnapsack_instance(
            n, max_weight=mw, seed=seed
        )
        _opt = optima[(n, mw, seed)]

        for params in _param_combinations(GROVER_PARAMS):
            print(f"\n  n={n} seed={seed} | params={params}")
            try:
                outcome = _run_limited(
                    solve_bkp_pure_grover,
                    values,
                    weights,
                    capacity,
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
                    continue

                sel, profit, weight, metrics = outcome["result"]
                row = _base_row(n, mw, seed, "Grover", params)
                row.update(_metrics_row(metrics, profit, weight, capacity, _opt))
                results.append(row)
                _checkpoint_result(row, values, weights, capacity)
                print(f"    profit={profit}  AR={row['approx_ratio']:.3f}"
                      f"  SP={row['success_prob']:.3f}"
                      f"  t={row['total_runtime_s']:.2f}s")
            except Exception as e:
                print(f"    FAILED: {e}")

    return pd.DataFrame(results)


def run_qaoa(optima):
    results = []
    print("\n" + "█" * 65)
    print("  STANDARD QAOA SWEEP")
    print("█" * 65)

    for (n, mw, seed) in INSTANCES:
        values, weights, capacity, _ = create_BinaryKnapsack_instance(
            n, max_weight=mw, seed=seed
        )
        _opt = optima[(n, mw, seed)]

        for params in _param_combinations(QAOA_PARAMS):
            print(f"\n  n={n} seed={seed} | p={params['p']}  maxiter={params['maxiter']}")
            try:
                outcome = _run_limited(
                    solve_binary_knapsack_QAOA_standard,
                    values,
                    weights,
                    capacity,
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
                    continue

                    sel, profit, weight, metrics, eval_counts, energy_history = outcome["result"]
                    row = _base_row(n, mw, seed, "QAOA", params)
                    row.update(_metrics_row(metrics, profit, weight, capacity, _opt))
                    results.append(row)
                    _checkpoint_result(row, values, weights, capacity)
                    # Save convergence data as CSV
                    csv_name = f"Plots/General/qaoa_n{n}_mw{mw}_seed{seed}_p{params['p']}_maxiter{params['maxiter']}.csv"
                    import pandas as pd
                    pd.DataFrame({'eval_count': eval_counts, 'energy': energy_history}).to_csv(csv_name, index=False)
                    # Plot convergence
                    import matplotlib.pyplot as plt
                    plt.figure()
                    plt.plot(eval_counts, energy_history, marker='o')
                    plt.xlabel('Eval Count')
                    plt.ylabel('Energy')
                    plt.title(f'QAOA Convergence n={n} seed={seed} p={params['p']}')
                    plt.grid(True)
                    plot_name = f"Plots/General/qaoa_n{n}_mw{mw}_seed{seed}_p{params['p']}_maxiter{params['maxiter']}.png"
                    plt.savefig(plot_name)
                    plt.close()
                    print(f"    profit={profit}  AR={row['approx_ratio']:.3f}  [convergence saved]")
            except Exception as e:
                print(f"    FAILED: {e}")

    return pd.DataFrame(results)


def run_qaoa_ws(optima):
    results = []
    print("\n" + "█" * 65)
    print("  WARM-STARTED QAOA SWEEP")
    print("█" * 65)

    for (n, mw, seed) in INSTANCES:
        values, weights, capacity, _ = create_BinaryKnapsack_instance(
            n, max_weight=mw, seed=seed
        )
        _opt = optima[(n, mw, seed)]

        for params in _param_combinations(QAOA_WS_PARAMS):
            print(f"\n  n={n} seed={seed} | p={params['p']}  maxiter={params['maxiter']}")
            try:
                outcome = _run_limited(
                    solve_binary_knapsack_QAOA_warm_started,
                    values,
                    weights,
                    capacity,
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
                    continue

                    sel, profit, weight, metrics, eval_counts, energy_history = outcome["result"]
                    row = _base_row(n, mw, seed, "WS_QAOA", params)
                    row.update(_metrics_row(metrics, profit, weight, capacity, _opt))
                    results.append(row)
                    _checkpoint_result(row, values, weights, capacity)
                    # Save convergence data as CSV
                    csv_name = f"Plots/General/wsqaoa_n{n}_mw{mw}_seed{seed}_p{params['p']}_maxiter{params['maxiter']}.csv"
                    import pandas as pd
                    pd.DataFrame({'eval_count': eval_counts, 'energy': energy_history}).to_csv(csv_name, index=False)
                    # Plot convergence
                    import matplotlib.pyplot as plt
                    plt.figure()
                    plt.plot(eval_counts, energy_history, marker='o', color='orange')
                    plt.xlabel('Eval Count')
                    plt.ylabel('Energy')
                    plt.title(f'WS-QAOA Convergence n={n} seed={seed} p={params['p']}')
                    plt.grid(True)
                    plot_name = f"Plots/General/wsqaoa_n{n}_mw{mw}_seed{seed}_p{params['p']}_maxiter{params['maxiter']}.png"
                    plt.savefig(plot_name)
                    plt.close()
                    print(f"    profit={profit}  AR={row['approx_ratio']:.3f}  [convergence saved]")
            except Exception as e:
                print(f"    FAILED: {e}")

    return pd.DataFrame(results)


def run_annealing(optima):
    results = []
    print("\n" + "█" * 65)
    print("  SIMULATED ANNEALING SWEEP")
    print("█" * 65)

    for (n, mw, seed) in INSTANCES:
        values, weights, capacity, _ = create_BinaryKnapsack_instance(
            n, max_weight=mw, seed=seed
        )
        _opt = optima[(n, mw, seed)]

        for params in _param_combinations(ANNEALING_PARAMS):
            print(f"\n  n={n} seed={seed} | num_reads={params['num_reads']}")
            try:
                outcome = _run_limited(
                    solve_binary_knapsack_annealing,
                    values,
                    weights,
                    capacity,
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
                    continue

                sel, profit, weight, metrics = outcome["result"]
                row = _base_row(n, mw, seed, "Annealing", params)
                row.update(_metrics_row(metrics, profit, weight, capacity, _opt))
                results.append(row)
                _checkpoint_result(row, values, weights, capacity)
                print(f"    profit={profit}  AR={row['approx_ratio']:.3f}"
                      f"  SP={row['success_prob']:.3f}"
                      f"  t={row['total_runtime_s']:.2f}s")
            except Exception as e:
                print(f"    FAILED: {e}")

    return pd.DataFrame(results)

# ═══════════════════════════════════════════════════════════════════════════════
# PLOTTING — per method, sweep over its own parameter
# ═══════════════════════════════════════════════════════════════════════════════

def _plot_param_sweep(df, method_name, sweep_param, filename):
    """
    For a single method: plot AR and Success Prob vs sweep_param,
    one line per (n, seed) combination.
    """
    if df.empty:
        return

    param_col = f"param_{sweep_param}"
    if param_col not in df.columns:
        return

    param_vals = sorted(df[param_col].unique())
    instances  = df[["n", "seed"]].drop_duplicates().values.tolist()
    colors     = plt.cm.tab10.colors

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"{method_name} — Parameter Sweep: {sweep_param}", fontsize=13)

    for metric, ax, title, ylim in [
        ("approx_ratio",  axes[0], "Approximation Ratio",  (0, 1.05)),
        ("success_prob",  axes[1], "Success Probability",  (0, 1.05)),
    ]:
        for idx, (n, seed) in enumerate(instances):
            sub = df[(df["n"] == n) & (df["seed"] == seed)]
            # average over any secondary params if present
            grp = sub.groupby(param_col)[metric].mean().reset_index()
            ax.plot(grp[param_col], grp[metric],
                    marker='o', linewidth=2,
                    color=colors[idx % len(colors)],
                    label=f"n={n} seed={seed}")

        ax.set_xlabel(sweep_param, fontsize=11)
        ax.set_ylabel(title, fontsize=11)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(ylim)
        ax.legend(fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {filename}")


def _plot_runtime_sweep(df, method_name, sweep_param, filename):
    """Runtime vs sweep_param."""
    if df.empty:
        return

    param_col = f"param_{sweep_param}"
    if param_col not in df.columns:
        return

    instances = df[["n", "seed"]].drop_duplicates().values.tolist()
    colors    = plt.cm.tab10.colors

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"{method_name} — Runtime vs {sweep_param}", fontsize=13)

    for col, ax, title in [
        ("total_runtime_s",   axes[0], "Total Runtime (s)"),
        ("quantum_runtime_s", axes[1], "Quantum Runtime (s)"),
    ]:
        for idx, (n, seed) in enumerate(instances):
            sub = df[(df["n"] == n) & (df["seed"] == seed)]
            grp = sub.groupby(param_col)[col].mean().reset_index()
            ax.plot(grp[param_col], grp[col],
                    marker='s', linewidth=2,
                    color=colors[idx % len(colors)],
                    label=f"n={n} seed={seed}")

        ax.set_xlabel(sweep_param, fontsize=11)
        ax.set_ylabel(title, fontsize=11)
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {filename}")

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    for checkpoint_file in [PROGRESS_CSV, INSTANCES_CSV]:
        if os.path.exists(checkpoint_file):
            os.remove(checkpoint_file)

    # 1. Pre-compute classical optima once
    optima = _get_instance_optima()

    all_dfs = []

    # 2. Run each method
    df_grover    = run_grover(optima) if RUN_GROVER else pd.DataFrame()
    df_qaoa      = run_qaoa(optima) if RUN_QAOA else pd.DataFrame()
    df_qaoa_ws   = run_qaoa_ws(optima) if RUN_QAOA_WS else pd.DataFrame()
    df_annealing = run_annealing(optima) if RUN_ANNEALING else pd.DataFrame()

    # 3. Save per-method CSVs
    for df, name in [
        (df_grover,    "grover"),
        (df_qaoa,      "qaoa"),
        (df_qaoa_ws,   "qaoa_ws"),
        (df_annealing, "annealing"),
    ]:
        if not df.empty:
            fname = f"Results/General/results_{name}.csv"
            df.to_csv(fname, index=False)
            print(f"[Saved] {fname}")
            all_dfs.append(df)

    # 4. Combined CSV
    if all_dfs:
        df_all = pd.concat(all_dfs, ignore_index=True)
        df_all.to_csv("Results/General/results_all_methods.csv", index=False)
        print("[Saved] Results/General/results_all_methods.csv")
        print("\n" + df_all.to_string(index=False))

    # 5. Per-method plots
    _plot_param_sweep(df_qaoa,      "QAOA",         "p",         "Plots/General/sweep_qaoa_p.png")
    _plot_param_sweep(df_qaoa,      "QAOA",         "maxiter",   "Plots/General/sweep_qaoa_maxiter.png")
    _plot_runtime_sweep(df_qaoa,    "QAOA",         "p",         "Plots/General/runtime_qaoa_p.png")
    _plot_runtime_sweep(df_qaoa,    "QAOA",         "maxiter",   "Plots/General/runtime_qaoa_maxiter.png")

    _plot_param_sweep(df_qaoa_ws,   "WS-QAOA",      "p",         "Plots/General/sweep_wsqaoa_p.png")
    _plot_param_sweep(df_qaoa_ws,   "WS-QAOA",      "maxiter",   "Plots/General/sweep_wsqaoa_maxiter.png")
    _plot_runtime_sweep(df_qaoa_ws, "WS-QAOA",      "p",         "Plots/General/runtime_wsqaoa_p.png")

    _plot_param_sweep(df_annealing, "Annealing",    "num_reads", "Plots/General/sweep_annealing_reads.png")
    _plot_runtime_sweep(df_annealing,"Annealing",   "num_reads", "Plots/General/runtime_annealing_reads.png")


if __name__ == "__main__":
    main()