import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.integrate import dblquad
from scipy.optimize import minimize

# Empirical data for the bivariate distribution p(x, y)
x_data = np.array([0, 1, 2, 3])  # Values for x
y_data = np.array([0, 1, 2, 3])  # Values for y
z_data = np.array([  # Empirical distribution p(x, y)
    [0.1, 0.2, 0.1, 0.1],
    [0.2, 0.3, 0.2, 0.1],
    [0.1, 0.2, 0.3, 0.2],
    [0.1, 0.1, 0.2, 0.3],
])

# Normalize the empirical distribution to ensure it's a valid PDF
z_data /= np.sum(z_data)

# Interpolate the empirical bivariate distribution as a continuous function
p_empirical = RectBivariateSpline(x_data, y_data, z_data)

# Function defined inside the integral
def f(x, y):
    return x + y  # Example: sum of x and y

# Define the integral with variable upper limits x2 and y2
def integral_solution(limits):
    x1, y1, x2, y2 = limits
    # Calculate the double integral of f(x, y) * p(x, y) over the given limits
    result, _ = dblquad(
        lambda x, y: f(x, y) * p_empirical.ev(x, y),  # Access scalar value
        y1, y2,  # Integration limits for y
        lambda _: x1, lambda _: x2  # Integration limits for x
    )
    return result

# Objective function to find x2 and y2 that satisfy the equation
def equation_to_solve(upper_limits):
    x2, y2 = upper_limits
    x1, y1 = 0, 0  # Known lower limits
    C_target = 0.2  # Desired value of the integral
    # Return the difference between the integral result and the target value
    integral_val = integral_solution([x1, y1, x2, y2])
    rst = integral_val - C_target
    #print(f"Integral value: {integral_val} with parameters: {[x1, y1, x2, y2]}, rst={rst}")
    return rst*rst

# Initial guess for x2 and y2
initial_guess = [3.0, 3.0]

# Solve for the upper limits x2 and y2
solution = minimize(equation_to_solve, initial_guess, method="BFGS", tol=1e-7)


if solution.success:
    x2_sol, y2_sol = solution.x
    #print(f"Solution {solution}")
    print(f"Found limits: x2={x2_sol}, y2={y2_sol}")
else:
    print("Failed to find a solution.")
