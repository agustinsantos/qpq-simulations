import numpy as np
from plot_system import SystemPlotter

# Simulate an empirical function with stochastic behavior
def empirical_function(x, y, n_samples=100):
    """
    Generates values based on an empirical distribution.
    The output is a sample generated from a base function with added random noise.
    """
    base_value = np.sin(x) + np.cos(y)  # Base deterministic function
    noise = np.random.normal(scale=0.5, size=n_samples)  # Random noise
    samples = base_value + noise
    return samples

# Define a constraint function
def constraint_function(x, y):
    """
    A sample constraint: distance to the ideal solution (x^2 + y^2 <= 4).
    Returns 0 for feasible points, and a positive value for infeasible points.
    """
    return max(0, x**2 + y**2 - 4)  # Inside a circle of radius 2

# Run and visualize
if __name__ == "__main__":
    plotter = SystemPlotter()
    plotter.plot_system_without_solutions(empirical_function, [constraint_function])