import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import time

# Qiskit Core & Primitives (V2)
from qiskit import transpile
from qiskit.primitives import StatevectorEstimator, StatevectorSampler
from qiskit.circuit.library import QAOAAnsatz
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

# Qiskit Aer & Runtime (For Noise - V2)
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from qiskit_aer.primitives import SamplerV2 as AerSampler
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime import QiskitRuntimeService

# Qiskit Optimization & Algorithms
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.converters import QuadraticProgramToQubo


from Knapsack_QUBO import build_bkp_qubo, qubo_to_ising

from Knapsack_Metrics import (
    _compute_metrics,
    _finalize_runtime_metrics,
    _print_metrics,
    _plot_convergence,
)


def _decode_result(optimal_params, ansatz, n, sampler=None, num_shots=1024):
    """
    Sample the QAOA circuit at optimal_params.
    Returns selected items, x vector, all counts, and number of feasible solutions found.
    """
    bound = ansatz.assign_parameters(optimal_params)
    bound = bound.decompose()  # Decompose high-level instructions
    bound.measure_all()

    if sampler is None:
        from qiskit.primitives import StatevectorSampler
        sampler = StatevectorSampler()

    job = sampler.run([bound], shots=num_shots)
    counts = job.result()[0].data.meas.get_counts()

    best_bits = max(counts, key=counts.get)[::-1]
    x = np.array([int(b) for b in best_bits])
    selected = [i for i in range(n) if x[i] > 0.5]

    return selected, x, counts



def solve_binary_knapsack_QAOA_standard(values, weights, capacity, p, maxiter,
                                        use_custom_qubo=True, use_noise=False,
                                        optimal_value=None, epsilon=0.05,
                                        num_shots=1024, plot=False):
    print("\n" + "=" * 60)
    print(f"Standard QAOA (p={p}, Custom QUBO={use_custom_qubo}, Noise={use_noise})")

    total_start = time.perf_counter()
    quantum_time = 0.0  # accumulated quantum wall time

    # --- 1. BUILD QUBO ---
    if use_custom_qubo:
        qp_bkp, n, K, P, W = build_bkp_qubo(values, weights, capacity)
        ising_hamiltonian, offset = qubo_to_ising(qp_bkp)
    else:
        qp_bkp = QuadraticProgram(name="BKP")
        n = len(values)
        for i in range(n):
            qp_bkp.binary_var(name=f"x{i}")
        linear_obj = {f"x{i}": float(values[i]) for i in range(n)}
        qp_bkp.maximize(linear=linear_obj)
        qp_bkp.linear_constraint(
            linear={f"x{i}": float(weights[i]) for i in range(n)},
            sense="<=", rhs=float(capacity), name="weight_limit",
        )
        penalty = sum(values) + 1.0
        converter = QuadraticProgramToQubo(penalty=penalty)
        qubo = converter.convert(qp_bkp)
        ising_hamiltonian, offset = qubo.to_ising()

    qaoa_ansatz = QAOAAnsatz(ising_hamiltonian, reps=p)
    qaoa_ansatz = qaoa_ansatz.decompose()  # Decompose to standard gates before transpilation

    # --- 2. SETUP ESTIMATOR ---
    if use_noise:
        service = QiskitRuntimeService()
        real_backend = service.least_busy(operational=True, simulator=False)
        print(f"  [Info] Extracting noise model from: {real_backend.name}")
        noise_model = NoiseModel.from_backend(real_backend, thermal_relaxation=False)
        estimator = AerEstimator(options={"backend_options": {"noise_model": noise_model}})
        final_sampler = AerSampler(options={"backend_options": {"noise_model": noise_model}})
        pm = generate_preset_pass_manager(target=real_backend.target, optimization_level=1)
        isa_ansatz = pm.run(qaoa_ansatz)
        isa_hamiltonian = ising_hamiltonian.apply_layout(isa_ansatz.layout)
        target_ansatz = isa_ansatz
        target_hamiltonian = isa_hamiltonian
        # Use optimizer loop and callback for noisy runs
        np.random.seed(1)
        initial_params = np.random.uniform(0, np.pi, target_ansatz.num_parameters)
        energy_history, eval_counts = [], []
        def cost_func(params):
            nonlocal quantum_time
            q_start = time.perf_counter()
            pub = (target_ansatz, target_hamiltonian, params)
            job = estimator.run(pubs=[pub])
            energy = float(job.result()[0].data.evs)
            quantum_time += time.perf_counter() - q_start
            energy_history.append(energy)
            eval_counts.append(len(energy_history))
            return energy
        print("  [Info] Running Optimization (noisy)...")
        res = minimize(cost_func, initial_params, method="COBYLA",
                       options={"maxiter": maxiter, "rhobeg": 1.0})
        print(f"  [Info] Optimal QUBO energy: {res.fun:.4f} (offset={offset:.4f})")
    else:
        estimator = StatevectorEstimator()
        final_sampler = StatevectorSampler()
        target_ansatz = qaoa_ansatz
        target_hamiltonian = ising_hamiltonian
        np.random.seed(1)
        initial_params = np.random.uniform(0, np.pi, target_ansatz.num_parameters)
        energy_history, eval_counts = [], []
        def cost_func(params):
            nonlocal quantum_time
            q_start = time.perf_counter()
            pub = (target_ansatz, target_hamiltonian, params)
            job = estimator.run(pubs=[pub])
            energy = float(job.result()[0].data.evs)
            quantum_time += time.perf_counter() - q_start
            energy_history.append(energy)
            eval_counts.append(len(energy_history))
            return energy
        print("  [Info] Running Optimization...")
        res = minimize(cost_func, initial_params, method="COBYLA",
                       options={"maxiter": maxiter, "rhobeg": 1.0})
        print(f"  [Info] Optimal QUBO energy: {res.fun:.4f} (offset={offset:.4f})")

    # --- 4. DECODE ---
    q_start = time.perf_counter()
    selected, _, counts = _decode_result(res.x, qaoa_ansatz, n,
                                         sampler=final_sampler, num_shots=num_shots)
    quantum_time += time.perf_counter() - q_start

    total_end = time.perf_counter()

    # --- 5. METRICS ---
    _opt_val = optimal_value if optimal_value is not None else sum(values)
    metrics = _compute_metrics(counts, values, weights, capacity, _opt_val, epsilon)
    _finalize_runtime_metrics(metrics, total_end - total_start, quantum_time)

    # use best from sampling if better than greedy decode
    profit = metrics["best_objective"]
    selected = metrics["best_selected"]
    weight = int(sum(weights[i] for i in selected))

    if weight > capacity:
        print(f"  [Warning] Infeasible solution (weight {weight} > capacity {capacity}).")

    # --- 6. PLOTTING ---
    _plot_convergence(
        eval_counts, energy_history,
        title    = "QAOA Convergence",
        label    = f"Standard QAOA (Noise={use_noise})",
        color    = "red" if use_noise else "blue",
        filename = f"standard_qaoa_noise_{use_noise}.png",
        show     = plot,
    )

    print(f"\nSelected items : {selected}")
    print(f"Total profit   : {profit}")
    print(f"Total weight   : {weight} / {capacity}")
    _print_metrics(metrics)

    return selected, profit, weight, metrics, eval_counts, energy_history
