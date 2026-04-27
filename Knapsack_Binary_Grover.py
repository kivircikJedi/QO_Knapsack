"""
Binary search with Grover optimizer for Knapsack problems.
"""

import math
import numpy as np
from time import perf_counter
from qiskit import QuantumCircuit
from qiskit.circuit.library import GroverOperator, DiagonalGate
from qiskit.primitives import StatevectorSampler
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from qiskit_aer.primitives import SamplerV2 as AerSampler
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime import QiskitRuntimeService

from Knapsack_Metrics import (
    _compute_metrics,
    _finalize_runtime_metrics,
    _print_metrics,
    _plot_grover_history,
)


def solve_bkp_pure_grover(values, weights, capacity,
                          num_shots=1024,
                          optimal_value=None,
                          epsilon=0.05,
                          use_noise=False,
                          plot=False):

    n        = len(values)
    N_states = 2 ** n
    v_min    = 0
    v_max    = int(sum(values))

    best_selected = []
    best_profit   = 0
    best_weight   = 0

    # ── Sampler Setup ──────────────────────────────────────────────────────
    pm           = None     # pass manager (only used with noise)
    noise_model  = None

    if use_noise:
        service      = QiskitRuntimeService()
        real_backend = service.least_busy(operational=True, simulator=False)
        print(f"  [Noise] Extracting noise model from: {real_backend.name}")
        noise_model  = NoiseModel.from_backend(real_backend, thermal_relaxation=False)
        sampler      = AerSampler(
            options={"backend_options": {"noise_model": noise_model}}
        )
        pm = generate_preset_pass_manager(
            target=real_backend.target, optimization_level=1
        )
    else:
        sampler = StatevectorSampler()

    # ── Accumulators ──────────────────────────────────────────────────────
    total_start   = perf_counter()
    quantum_time  = 0.0

    iteration_log    = []   # (v_target, result_str)
    iteration_counts = []   # counts dict per iteration

    print("\n" + "=" * 65)
    print(f"Pure Grover's Search + Binary Search  (Noise={use_noise})")
    print("=" * 65)

    while v_min <= v_max:
        v_target = (v_min + v_max) // 2
        print(f"\n[Search] Checking profit >= {v_target}  (Range: {v_min}-{v_max})")

        # ── 1. Phase Oracle ───────────────────────────────────────────────
        oracle_diagonal    = np.ones(N_states)
        valid_states_count = 0

        for i in range(N_states):
            bin_str = format(i, f'0{n}b')  # Use big-endian consistently
            # Decode: bit i is at position (n-1-i) in big-endian string
            w = sum(weights[j] for j in range(n) if bin_str[n-1-j] == '1')
            v = sum(values[j]  for j in range(n) if bin_str[n-1-j] == '1')
            if w <= capacity and v >= v_target:
                oracle_diagonal[i] = -1
                valid_states_count += 1

        if valid_states_count == 0:
            print(f"  [Infeasible] No valid states for >= {v_target}.")
            iteration_log.append((v_target, 'infeasible'))
            iteration_counts.append({})
            v_max = v_target - 1
            continue

        # ── 2. Grover Operator ────────────────────────────────────────────
        oracle_qc = QuantumCircuit(n)
        oracle_qc.append(DiagonalGate(oracle_diagonal.tolist()), range(n))
        grover_op = GroverOperator(oracle_qc)

        # ── 3. Optimal iterations k ───────────────────────────────────────
        k = max(1, math.floor((math.pi / 4) *
                               math.sqrt(N_states / valid_states_count)))
        print(f"  [Circuit] {valid_states_count} target states, k={k} iterations")

        # ── 4. Full circuit ───────────────────────────────────────────────
        qc = QuantumCircuit(n)
        qc.h(range(n))
        for _ in range(k):
            qc.compose(grover_op, inplace=True)
        qc.measure_all()

        # ── 5. Transpile if noisy ─────────────────────────────────────────
        run_qc = pm.run(qc) if use_noise else qc

        # ── 6. Execute ────────────────────────────────────────────────────
        q_start = perf_counter()
        job     = sampler.run([run_qc], shots=num_shots)
        counts  = job.result()[0].data.meas.get_counts()
        quantum_time += perf_counter() - q_start

        iteration_counts.append(counts)

        # ── 7. Decode most probable ───────────────────────────────────────
        most_probable = max(counts, key=counts.get)
        bin_str   = most_probable[::-1]          # little-endian fix
        selected  = [j for j in range(n) if bin_str[j] == '1']

        actual_weight = int(sum(weights[i] for i in selected))
        actual_profit = int(sum(values[i]  for i in selected))

        # ── 8. Update binary search bounds ────────────────────────────────
        if actual_weight <= capacity and actual_profit >= v_target:
            print(f"  [Feasible]  Profit={actual_profit}, Weight={actual_weight}")
            iteration_log.append((v_target, 'feasible'))

            if actual_profit > best_profit:
                best_profit   = actual_profit
                best_weight   = actual_weight
                best_selected = selected

            v_min = actual_profit + 1
        else:
            print(f"  [Failed]    Most probable state was not valid.")
            iteration_log.append((v_target, 'failed'))
            v_max = v_target - 1

    total_end = perf_counter()

    # ── 9. Metrics — use ONLY the last successful Grover call ─────────────
    best_iter_idx = None
    for idx, (_, result) in enumerate(iteration_log):
        if result == 'feasible':
            best_iter_idx = idx

    if best_iter_idx is not None and iteration_counts[best_iter_idx]:
        counts_for_metrics = iteration_counts[best_iter_idx]
    elif iteration_counts:
        counts_for_metrics = next(
            (c for c in reversed(iteration_counts) if c), {}
        )
    else:
        counts_for_metrics = {}

    counts_for_metrics = {k[::-1]: v for k, v in counts_for_metrics.items()}

    _opt_val = optimal_value if optimal_value is not None else int(sum(values))
    metrics  = _compute_metrics(counts_for_metrics, values, weights, capacity,
                                _opt_val, epsilon)
    _finalize_runtime_metrics(metrics, total_end - total_start, quantum_time)

    # ── 10. Extra iteration-level summary ─────────────────────────────────
    metrics["num_grover_iterations"] = len(iteration_log)
    metrics["num_feasible_iters"]    = sum(1 for _, r in iteration_log if r == 'feasible')
    metrics["num_failed_iters"]      = sum(1 for _, r in iteration_log if r == 'failed')
    metrics["num_infeasible_iters"]  = sum(1 for _, r in iteration_log if r == 'infeasible')

    # ── 11. Plot ───────────────────────────────────────────────────────────
    _plot_grover_history(
        iteration_log, best_profit,
        filename = f"grover_binary_search_noise_{use_noise}.png",
        show     = plot,
    )

    # ── 12. Print ──────────────────────────────────────────────────────────
    print("\n" + "-" * 65)
    print(f"  Noise                  : {use_noise}")
    print(f"  Grover iterations      : {metrics['num_grover_iterations']}")
    print(f"  Feasible / Failed / Infeasible : "
          f"{metrics['num_feasible_iters']} / "
          f"{metrics['num_failed_iters']} / "
          f"{metrics['num_infeasible_iters']}")
    print(f"Final Optimal Selection : {best_selected}")
    print(f"Final Optimal Profit    : {best_profit}")
    print(f"Final Optimal Weight    : {best_weight} / {capacity}")
    _print_metrics(metrics)

    return best_selected, best_profit, best_weight, metrics