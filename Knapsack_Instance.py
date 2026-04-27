"""
    Generate Knapsack problem instances
"""

import numpy as np

def create_BinaryKnapsack_instance(n, max_weight=10, max_value=10, seed=1):
    np.random.seed(seed)
    weights = np.random.randint(1, max_weight, size=n)
    values = np.random.randint(1, max_value, size=n)
    quadratic_values = np.random.randint(1, max_value, size=(n, n))
    capacity = 0
    for i in range(int(n/2)+1):
        capacity += weights[i]
    print(f"Generated Binary Knapsack instance with {n} items:")
    print(f"Values  : {values}")
    print(f"Weights : {weights}")
    print(f"Capacity: {capacity}")
    return values, weights, capacity, quadratic_values


def create_BinaryKnapsack_instance_capacity(n, capacity=10, max_value=10, seed=1):
    np.random.seed(seed)
    # Ensure valid weight ranges: min weight at least 1, max weight > min weight
    min_weight = max(1, int(capacity // n))
    max_weight = max(min_weight + 1, int(capacity // n * 4))
    weights = np.random.randint(min_weight, max_weight, size=n)
    values = np.random.randint(1, max_value, size=n)
    quadratic_values = np.random.randint(1, max_value, size=(n, n))
    capacity = capacity
    print(f"Generated Binary Knapsack instance with {n} items:")
    print(f"Values  : {values}")
    print(f"Weights : {weights}")
    print(f"Capacity: {capacity}")
    return values, weights, capacity, quadratic_values