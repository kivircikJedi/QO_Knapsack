"""
Compute metrics
"""
import numpy as np
import matplotlib.pyplot as plt


def _compute_time_to_solution_s(single_run_time_s, success_probability, target_confidence=0.99):
    """Time needed to reach the target confidence of observing a successful run."""
    if single_run_time_s is None or success_probability is None:
        return None

    if success_probability <= 0:
        return None

    if success_probability >= 1:
        return float(single_run_time_s)

    repetitions = np.log(1 - target_confidence) / np.log(1 - success_probability)
    return float(single_run_time_s) * float(repetitions)


def _finalize_runtime_metrics(metrics, total_runtime_s, quantum_runtime_s, target_confidence=0.99):
    metrics["total_runtime_s"] = total_runtime_s
    metrics["quantum_runtime_s"] = quantum_runtime_s
    metrics["time_to_solution_s"] = _compute_time_to_solution_s(
        total_runtime_s,
        metrics.get("success_probability"),
        target_confidence=target_confidence,
    )
    metrics["tts_target_confidence"] = target_confidence
    return metrics


def _compute_metrics(counts, values, weights, capacity, optimal_value, epsilon=0.05):
    n = len(values)
    total_shots = sum(counts.values())

    num_feasible_shots = 0
    best_profit = 0
    best_selected = []

    # --- First pass: find best feasible profit ---
    for bitstring, count in counts.items():
        bits = bitstring[::-1]
        x = np.array([int(b) for b in bits[:n]])
        w = int(np.dot(x, weights))
        p = int(np.dot(x, values))

        if w <= capacity:
            num_feasible_shots += count
            if p > best_profit:
                best_profit = p
                best_selected = [i for i in range(n) if x[i] > 0.5]

    # --- Second pass: count successful shots (within epsilon of BEST FOUND profit) ---
    num_successful_shots = 0
    for bitstring, count in counts.items():
        bits = bitstring[::-1]
        x = np.array([int(b) for b in bits[:n]])
        w = int(np.dot(x, weights))
        p = int(np.dot(x, values))

        if w <= capacity and best_profit > 0 and p >= (1 - epsilon) * best_profit:
            num_successful_shots += count

    success_probability = num_successful_shots / total_shots if total_shots > 0 else 0.0
    approximation_ratio = best_profit / optimal_value        if optimal_value > 0 else 0.0

    metrics = {
        "num_feasible_shots"    : num_feasible_shots,    # metric 1
        "best_objective"        : best_profit,           # metric 2a
        "best_selected"         : best_selected,
        "num_successful_shots"  : num_successful_shots,  # metric 2b
        "total_shots"           : total_shots,
        "success_probability"   : success_probability,   # metric 3
        "approximation_ratio"   : approximation_ratio,   # metric 4
        "total_runtime_s"       : None,                  # metric 5
        "quantum_runtime_s"     : None,                  # metric 6
        "time_to_solution_s"    : None,                  # metric 7
        "tts_target_confidence" : 0.99,
    }
    return metrics



def _print_metrics(metrics):
    print("\n" + "-" * 50)
    print("  METRICS SUMMARY")
    print("-" * 50)
    print(f"  1. Feasible repetitions         : {metrics['num_feasible_shots']} / {metrics['total_shots']} shots")
    print(f"  2. Best objective value         : {metrics['best_objective']}")
    print(f"     Successful feasible reps (ε) : {metrics['num_successful_shots']} / {metrics['num_feasible_shots']} feasible shots")
    print(f"  3. Success probability          : {metrics['success_probability']:.4f}")
    print(f"  4. Approximation ratio          : {metrics['approximation_ratio']:.4f}")
    print(f"  5. Total runtime                : {metrics['total_runtime_s']:.3f} s")
    print(f"  6. Quantum runtime              : {metrics['quantum_runtime_s']:.3f} s")
    tts = metrics.get("time_to_solution_s")
    if tts is None:
        print("  7. Time to solution             : None")
    else:
        confidence = metrics.get("tts_target_confidence", 0.99)
        print(f"  7. Time to solution             : {tts:.3f} s @ {confidence:.0%} confidence")
    print("-" * 50)



def _plot_convergence(eval_counts, energy_history, title, label, color, filename, show=True):
    """
    Generic convergence plot for QAOA-style energy histories.
    
    Parameters
    ----------
    eval_counts    : list  – x-axis (evaluation indices)
    energy_history : list  – y-axis (energy values)
    title          : str   – plot title
    label          : str   – legend label
    color          : str   – line color
    filename       : str   – output .png filename
    show           : bool  – whether to call plt.show()
    """
    plt.figure(figsize=(8, 4))
    plt.plot(eval_counts, energy_history, color=color, linewidth=2, label=label)
    plt.title(title, fontsize=14)
    plt.xlabel("Evaluations", fontsize=12)
    plt.ylabel(r"Energy $\langle H \rangle$", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    if show:
        plt.show(block=False)
    else:
        plt.close()


def _plot_grover_history(iteration_log, best_profit, filename, show=True):
    """
    Scatter plot of Grover binary search iteration history.

    Parameters
    ----------
    iteration_log : list of (v_target, result) tuples
    best_profit   : int/float – best profit found
    filename      : str       – output .png filename
    show          : bool      – whether to call plt.show()
    """
    from matplotlib.patches import Patch

    targets = [v for v, _ in iteration_log]
    colors  = ['green' if r == 'feasible' else ('orange' if r == 'failed' else 'red')
               for _, r in iteration_log]

    plt.figure(figsize=(8, 4))
    plt.scatter(range(len(targets)), targets, c=colors, s=80, zorder=3)
    plt.plot(range(len(targets)), targets, 'k--', linewidth=1, alpha=0.4)
    plt.axhline(best_profit, color='blue', linestyle='--')
    plt.xticks(range(len(targets)), [f"iter {i}" for i in range(len(targets))],
               rotation=30, ha='right')
    plt.ylabel("Target profit threshold")
    plt.title("Grover Binary Search – Iteration History")
    plt.legend(handles=[
        Patch(color='green',  label='Feasible'),
        Patch(color='orange', label='Failed (meas.)'),
        Patch(color='red',    label='Infeasible (oracle)'),
        plt.Line2D([0], [0], color='blue', linestyle='--', label=f'Best = {best_profit}'),
    ])
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    if show:
        plt.show(block=False)
    else:
        plt.close()


def _plot_annealing_hist(profits, best_profit, sampler_type, filename, show=True):
    """
    Histogram of annealing solution profits.

    Parameters
    ----------
    profits      : list  – profit value per shot
    best_profit  : int   – best found profit
    sampler_type : str   – label string
    filename     : str   – output .png filename
    show         : bool  – whether to call plt.show()
    """
    plt.figure(figsize=(8, 4))
    plt.hist(profits, bins=30, alpha=0.7, color='green')
    plt.axvline(best_profit, color='red', linestyle='--',
                label=f'Best profit = {best_profit}')
    plt.xlabel("Profit")
    plt.ylabel("Frequency")
    plt.title(f"Annealing ({sampler_type}) – Distribution of solutions")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    if show:
        plt.show(block=False)
    else:
        plt.close()