import numpy as np
from scipy.interpolate import interp1d
from scipy.integrate import quad
from scipy.optimize import root

# Empirical data for the distribution p(x)
x_data = np.array([0, 1, 2, 3, 4])  # Values for x
y_data = np.array([0.1, 0.4, 0.3, 0.15, 0.05])  # PDF values at x_data

# Normalize the distribution to ensure it's a proper PDF
y_data = y_data / np.trapz(y_data, x_data)

# Interpolate the empirical distribution
p_empirical = interp1d(x_data, y_data, bounds_error=False, fill_value=0)

# Function defined inside the integral
def f(x):
    return x**2  # Example: square of x

# Define the integral with variable limits
def integral_solution(b):
    a = 0  # Lower limit fixed at 0
    result, _ = quad(lambda x: f(x) * p_empirical(x), a, b)
    return result

# Objective function to find the upper limit b
def equation_to_solve(b):
    C_target = 0.5  # Desired value of the integral
    return integral_solution(b) - C_target

# Initial guess for the upper limit b
initial_b = 3.0

# Solve for the upper limit b
solution = root(equation_to_solve, initial_b)

if solution.success:
    b_sol = solution.x[0]
    print(f"Found upper limit: b={b_sol}")
else:
    print("Failed to find a solution.")
