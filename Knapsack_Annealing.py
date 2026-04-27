import numpy as np
import time
import dimod
import matplotlib.pyplot as plt

from Knapsack_QUBO import build_bkp_qubo
from Knapsack_Metrics import (
    _compute_metrics,
    _finalize_runtime_metrics,
    _print_metrics,
    _plot_annealing_hist,
    _plot_convergence,
)

try:
    import openjij as oj
    HAS_OPENJIJ = True
except ImportError:
    HAS_OPENJIJ = False
    print("OpenJij not installed. Falling back to dimod's simulated annealing sampler.")


def solve_binary_knapsack_annealing(values, weights, capacity,
                                    num_reads=100,
                                    sampler_type='simulated',
                                    optimal_value=None,
                                    epsilon=0.05,
                                    plot=True, **sampler_kwargs):

    print("\n" + "-" * 60)
    print(f"Annealing ({sampler_type}) for Binary Knapsack")

    total_start = time.perf_counter()

    # 1. Build QUBO
    qp, n_items, K, P, W = build_bkp_qubo(values, weights, capacity)

    # 2. Convert QUBO to BQM
    linear    = qp.objective.linear.to_dict(use_name=True)
    quadratic = qp.objective.quadratic.to_dict(use_name=True)
    bqm = dimod.BinaryQuadraticModel(linear, quadratic, 0.0, dimod.BINARY)

    # 3. Choose sampler
    if sampler_type == 'simulated':
        if HAS_OPENJIJ:
            sampler = oj.SASampler()
        else:
            sampler = dimod.SimulatedAnnealingSampler()
    else:
        raise ValueError("sampler_type must be 'simulated' (or 'quantum' if enabled)")

    # 4. Sample  (quantum/annealing time)
    print(f"  Sampling with {num_reads} reads...")
    quantum_start = time.perf_counter()
    sampleset = sampler.sample(bqm, num_reads=num_reads, **sampler_kwargs)
    quantum_time = time.perf_counter() - quantum_start

    # 5. Build counts dict  {bitstring_of_x_vars: count}
    #    keyed only on the n_items x-variables so it matches _compute_metrics format
    #    Also track energy history as cumulative best energy
    var_names = list(bqm.variables)
    counts = {}
    best_profit  = -np.inf
    best_weight  = None
    best_selected = None
    
    # Energy history: track best energy found as function of sample index
    energy_history = []
    eval_counts = []
    best_energy_so_far = np.inf

    for sample_idx, sample_vec in enumerate(sampleset.record.sample):
        sample_dict = {var_names[i]: int(sample_vec[i]) for i in range(len(var_names))}
        current_energy = float(sampleset.record.energy[sample_idx])

        # Update best energy so far
        if current_energy < best_energy_so_far:
            best_energy_so_far = current_energy

        # Record energy history at selected checkpoints for large num_reads
        # Sample at log-spaced intervals plus final point
        checkpoint_indices = set([len(sampleset) - 1])  # Always include final
        if len(sampleset) > 1:
            # Add log-spaced checkpoints
            log_indices = np.logspace(0, np.log10(len(sampleset) - 1), 
                                      min(10, len(sampleset))).astype(int)
            checkpoint_indices.update(log_indices)
        
        if sample_idx in checkpoint_indices:
            energy_history.append(best_energy_so_far)
            eval_counts.append(sample_idx + 1)

        # bitstring over x0..x(n-1) in little-endian order (index 0 = leftmost char)
        bitstring = "".join(str(sample_dict.get(f'x{i}', 0)) for i in range(n_items))
        counts[bitstring] = counts.get(bitstring, 0) + 1

        sel    = [i for i in range(n_items) if sample_dict.get(f'x{i}', 0) == 1]
        profit = sum(values[i] for i in sel)
        weight = sum(weights[i] for i in sel)

        if weight <= capacity and profit > best_profit:
            best_profit   = profit
            best_weight   = weight
            best_selected = sel

    # 6. Fallback if no feasible solution found
    if best_selected is None:
        print("  [Warning] No feasible solution found. Returning lowest-energy sample.")
        best_energy_idx = np.argmin(sampleset.record.energy)
        best_vec        = sampleset.record.sample[best_energy_idx]
        best_dict       = {var_names[i]: int(best_vec[i]) for i in range(len(var_names))}
        best_selected   = [i for i in range(n_items) if best_dict.get(f'x{i}', 0) == 1]
        best_profit     = sum(values[i] for i in best_selected)
        best_weight     = sum(weights[i] for i in best_selected)

    total_end = time.perf_counter()

    # 7. METRICS  (reuse shared _compute_metrics)
    # counts keys are already in the format _compute_metrics expects:
    # bitstring[i] == str(x_i), no reversal needed — pass as-is but
    # _compute_metrics does [::-1] internally, so we store reversed
    counts_for_metrics = {k[::-1]: v for k, v in counts.items()}

    _opt_val = optimal_value if optimal_value is not None else sum(values)
    metrics  = _compute_metrics(counts_for_metrics, values, weights, capacity, _opt_val, epsilon)
    _finalize_runtime_metrics(metrics, total_end - total_start, quantum_time)

    # 8. Plot histogram
    profits = []
    for bitstring, cnt in counts.items():
        x = np.array([int(b) for b in bitstring])
        profits.extend([int(np.dot(x, values))] * cnt)

    _plot_annealing_hist(
        profits, best_profit, sampler_type,
        filename = f"annealing_{sampler_type}_hist.png",
        show     = plot,
    )

    if best_weight > capacity:
        print(f"  [Warning] Infeasible solution (weight {best_weight} > capacity {capacity}).")

    print(f"\nSelected items : {best_selected}")
    print(f"Total profit   : {best_profit}")
    print(f"Total weight   : {best_weight} / {capacity}")
    _print_metrics(metrics)

    return best_selected, best_profit, best_weight, metrics, eval_counts, energy_history