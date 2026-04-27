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
from qiskit_optimization.algorithms import WarmStartQAOAOptimizer, SlsqpOptimizer
from qiskit_algorithms import QAOA as HighLevelQAOA
from qiskit_algorithms.optimizers import COBYLA as HighLevelCOBYLA

from Knapsack_QUBO import build_bkp_qubo, qubo_to_ising

from Knapsack_Metrics import (
    _compute_metrics,
    _finalize_runtime_metrics,
    _print_metrics,
    _plot_convergence,
)



def solve_binary_knapsack_QAOA_warm_started(values, weights, capacity, p, maxiter,
                                            use_noise=False, optimal_value=None,
                                            epsilon=0.05, num_shots=1024, plot=False):
    print("\n" + "=" * 60)
    print(f"Warm-Started QAOA (p={p}, Noise={use_noise})")

    total_start = time.perf_counter()
    quantum_time = 0.0

    # 1. Build High-Level Model
    qp_bkp = QuadraticProgram(name="BKP_WarmStart")
    n = len(values)
    for i in range(n):
        qp_bkp.binary_var(name=f"x{i}")
    linear_obj = {f"x{i}": float(values[i]) for i in range(n)}
    qp_bkp.maximize(linear=linear_obj)
    qp_bkp.linear_constraint(
        linear={f"x{i}": float(weights[i]) for i in range(n)},
        sense="<=", rhs=float(capacity), name="weight_limit",
    )

    energy_history, eval_counts = [], []
    quantum_times_per_call = []

    def store_intermediate_result(eval_count, parameters, mean, std):
        eval_counts.append(eval_count)
        energy_history.append(mean)
        quantum_times_per_call.append(time.perf_counter())  # timestamp


    # 2. Setup Sampler and QAOA ansatz (decompose for Aer noise)
    if use_noise:
        service = QiskitRuntimeService()
        real_backend = service.least_busy(operational=True, simulator=False)
        print(f"  [Info] Extracting noise model from: {real_backend.name}")
        noise_model = NoiseModel.from_backend(real_backend, thermal_relaxation=False)
        sampler = AerSampler(options={"backend_options": {"noise_model": noise_model}})
        # Build QUBO and convert to Ising operator for QAOAAnsatz
        converter = QuadraticProgramToQubo()
        qubo = converter.convert(qp_bkp)
        ising_hamiltonian, offset = qubo.to_ising()
        qaoa_ansatz = QAOAAnsatz(ising_hamiltonian, reps=p).decompose()
        # Instead of using HighLevelQAOA, run the sampler directly as in standard QAOA
        # (The rest of the function will need to branch here)
        # Save these for use below
        noisy_sampler = sampler
        noisy_ansatz = qaoa_ansatz
        noisy_hamiltonian = ising_hamiltonian
    else:
        sampler = StatevectorSampler()
        qaoa_factory = HighLevelQAOA

    # 3. Algorithms Pipeline
    print("  [Info] Running Classical Pre-solver (SLSQP)...")
    pre_solver = SlsqpOptimizer()


    if use_noise:
        # Manual optimizer loop for noisy warmstart QAOA (Aer compatible)
        print("  [Info] Running Warm-Started Optimization (noisy, manual optimizer loop)...")
        # No classical pre-solver for noisy manual optimizer loop (not supported for binary vars)
        # Initial parameters: can use zeros or random
        np.random.seed(1)
        initial_params = np.random.uniform(0, np.pi, noisy_ansatz.num_parameters)
        # Define cost function for optimizer
        def cost_func(params):
            # Build and decompose ansatz for each parameter set
            bound = noisy_ansatz.assign_parameters(params)
            bound = bound.decompose()
            bound.measure_all()
            job = noisy_sampler.run([bound], shots=num_shots)
            counts = job.result()[0].data.meas.get_counts()
            # Use mean energy as cost
            mean_energy = 0.0
            total_counts = 0
            for bitstr, cnt in counts.items():
                x = np.array([int(b) for b in bitstr[::-1][:n]])
                penalty = 0.0
                if np.dot(x, weights) > capacity:
                    penalty = 1e6
                mean_energy += (-np.dot(x, values) + penalty) * cnt
                total_counts += cnt
            mean_energy /= total_counts
            eval_counts.append(len(eval_counts) + 1)
            energy_history.append(mean_energy)
            return mean_energy
        # Run optimizer
        from scipy.optimize import minimize
        q_start = time.perf_counter()
        res = minimize(cost_func, initial_params, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 1.0})
        quantum_time = time.perf_counter() - q_start
        total_end = time.perf_counter()
        # Decode result
        bound = noisy_ansatz.assign_parameters(res.x)
        bound = bound.decompose()
        bound.measure_all()
        job = noisy_sampler.run([bound], shots=num_shots)
        counts = job.result()[0].data.meas.get_counts()
        bitstring = max(counts, key=counts.get)[::-1]
        x = np.array([int(b) for b in bitstring[:n]])
        selected = [i for i in range(n) if x[i] > 0.5]
        profit = sum(values[i] for i in selected)
        weight = sum(weights[i] for i in selected)
        # Metrics
        best_bits = "".join(str(int(b)) for b in x)
        counts_metrics = {best_bits[::-1]: num_shots}
        _opt_val = optimal_value if optimal_value is not None else sum(values)
        metrics = _compute_metrics(counts_metrics, values, weights, capacity, _opt_val, epsilon)
        _finalize_runtime_metrics(metrics, total_end - total_start, quantum_time)
        selected = metrics["best_selected"]
        profit   = metrics["best_objective"]
        weight   = int(sum(weights[i] for i in selected))
    else:
        qaoa_mes = qaoa_factory(
            sampler=sampler,
            optimizer=HighLevelCOBYLA(maxiter=maxiter),
            reps=p,
            callback=store_intermediate_result
        )
        ws_qaoa = WarmStartQAOAOptimizer(
            pre_solver=pre_solver,
            relax_for_pre_solver=True,
            qaoa=qaoa_mes,
            epsilon=0.01
        )
        # 4. Optimize  (quantum time ≈ total QAOA block)
        print("  [Info] Running Warm-Started Optimization...")
        q_start = time.perf_counter()
        result = ws_qaoa.solve(qp_bkp)
        quantum_time = time.perf_counter() - q_start  # approximation for WS-QAOA
        total_end = time.perf_counter()
        # 5. Build counts from result for metric computation
        #    WarmStart returns a single solution; we create a synthetic counts dict
        x_opt = result.x[:n]
        best_bits = "".join(str(int(round(v))) for v in x_opt)
        counts = {best_bits[::-1]: num_shots}   # treat the single result as all shots
        # 6. METRICS
        _opt_val = optimal_value if optimal_value is not None else sum(values)
        metrics = _compute_metrics(counts, values, weights, capacity, _opt_val, epsilon)
        _finalize_runtime_metrics(metrics, total_end - total_start, quantum_time)
        selected = metrics["best_selected"]
        profit   = metrics["best_objective"]
        weight   = int(sum(weights[i] for i in selected))


    # Only do post-processing here if not already done in the branch
    # (Noisy branch already sets selected, profit, weight, metrics)

    if weight > capacity:
        print(f"  [Warning] Infeasible solution (weight {weight} > capacity {capacity}).")

    # 7. Plotting
    _plot_convergence(
        eval_counts, energy_history,
        title    = "Warm-Started QAOA Convergence",
        label    = f"WS-QAOA (Noise={use_noise})",
        color    = "darkorange" if use_noise else "green",
        filename = f"ws_qaoa_noise_{use_noise}.png",
        show     = plot,
    )

    print(f"\nSelected items : {selected}")
    print(f"Total profit   : {profit}")
    print(f"Total weight   : {weight} / {capacity}")
    _print_metrics(metrics)

    return selected, profit, weight, metrics, eval_counts, energy_history