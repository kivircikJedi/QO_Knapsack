"""
    Binary Knapsack (BKP) QUBO formulation
"""

import logging
import numpy as np

from qiskit_optimization.problems import QuadraticProgram


# ─────────────────────────────────────────────────────────────────────────────
# 1. Binary Knapsack
# ─────────────────────────────────────────────────────────────────────────────
def build_bkp_qubo(values, weights, capacity):
    n = len(values)
    W = int(capacity)
    
    # Penalty must strictly exceed the maximum possible profit
    P = float(np.sum(values)) + 1.0

    # Determine the number of slack bits required
    K = int(np.ceil(np.log2(W + 1)))

    qp = QuadraticProgram(name="BKP_QUBO")
    x_names = [f"x{i}" for i in range(n)]
    y_names = [f"y{k}" for k in range(K)]
    
    for name in x_names + y_names:
        qp.binary_var(name=name)

    # Calculate exact slack coefficients using the remainder method
    slack_coeffs = []
    current_sum = 0
    for k in range(K - 1):
        val = 2**k
        slack_coeffs.append(float(val))
        current_sum += val
    
    # The final coefficient fills the exact gap to W
    slack_coeffs.append(float(W - current_sum))

    # Extend vectors (w array combining item weights and slack coefficients)
    a = [float(weights[i]) for i in range(n)] + slack_coeffs
    all_names = x_names + y_names
    N_total = len(all_names)

    linear_coeffs    = {}
    quadratic_coeffs = {}

    # Build the diagonal (linear) elements of the Q matrix
    for j in range(N_total):
        lin_val = P * (a[j]**2 - 2.0 * W * a[j])
        if j < n:  # Subtract the objective value only for item variables
            lin_val -= float(values[j])
        linear_coeffs[all_names[j]] = lin_val

    # Build the off-diagonal (quadratic) elements of the Q matrix
    for j in range(N_total):
        for l in range(j + 1, N_total):
            # Multiply by 2.0 to account for standard upper-triangular QUBO format
            quadratic_coeffs[(all_names[j], all_names[l])] = 2.0 * P * a[j] * a[l]

    constant_offset = P * (W ** 2)
    qp.minimize(linear=linear_coeffs, quadratic=quadratic_coeffs, constant=constant_offset)
    
    return qp, n, K, P, W

    
def qubo_to_ising(qp):
    """Convert a minimization QuadraticProgram QUBO to an Ising SparsePauliOp."""
    ising_hamiltonian, offset = qp.to_ising()
    return ising_hamiltonian, offset