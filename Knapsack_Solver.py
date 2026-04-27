import gurobipy as gp
from gurobipy import GRB
import numpy as np

def solve_binary_knapsack_gurobi(values, weights, capacity):
    n = len(values)
    model = gp.Model("Knapsack")
    model.setParam('OutputFlag', 0) 
    
    # Create binary variables for item selection
    x = model.addVars(n, vtype=GRB.BINARY, name="x")
    
    # Set objective: maximize total value
    model.setObjective(gp.quicksum(values[i] * x[i] for i in range(n)), GRB.MAXIMIZE)
    
    # Add constraint: total weight must not exceed capacity
    model.addConstr(gp.quicksum(weights[i] * x[i] for i in range(n)) <= capacity, "WeightConstraint")
    
    # Optimize the model
    model.optimize()
    
    # Extract results
    selected_items = [i for i in range(n) if x[i].X > 0.5]
    total_value = sum(values[i] for i in selected_items)
    total_weight = sum(weights[i] for i in selected_items)
    print(f"Selected items (Gurobi) : {selected_items}")
    print(f"Total profit   (Gurobi) : {total_value}")
    print(f"Total weight   (Gurobi) : {total_weight} / {capacity}")
    return selected_items, total_value, total_weight

def solve_quadratic_knapsack_gurobi(values, weights, quadratic_values, capacity):
    n = len(values)
    model = gp.Model("QuadraticKnapsack")
    model.setParam('OutputFlag', 0) 
    
    # Create binary variables for item selection
    x = model.addVars(n, vtype=GRB.BINARY, name="x")
    
    # Set objective: maximize total value (linear + quadratic)
    linear_part = gp.quicksum(values[i] * x[i] for i in range(n))
    quadratic_part = gp.quicksum(quadratic_values[i, j] * x[i] * x[j] 
                                 for i in range(n) for j in range(i + 1, n))
    model.setObjective(linear_part + quadratic_part, GRB.MAXIMIZE)
    
    # Add constraint: total weight must not exceed capacity
    model.addConstr(gp.quicksum(weights[i] * x[i] for i in range(n)) <= capacity, "WeightConstraint")
    
    # Optimize the model
    model.optimize()
    
    # Extract results
    selected_items = [i for i in range(n) if x[i].X > 0.5]
    total_value = sum(values[i] for i in selected_items) + sum(quadratic_values[i, j] for i in selected_items for j in selected_items if i < j)
    total_weight = sum(weights[i] for i in selected_items)
    print(f"Selected items (Gurobi) : {selected_items}")
    print(f"Total profit   (Gurobi) : {total_value}")
    print(f"Total weight   (Gurobi) : {total_weight} / {capacity}")
    return selected_items, total_value, total_weight
