import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from scipy.integrate import dblquad
from scipy.optimize import minimize

# Generate synthetic data with multiple peaks
np.random.seed(42)
data1 = np.random.multivariate_normal([1, 1], [[0.1, 0], [0, 0.1]], size=200)
data2 = np.random.multivariate_normal([3, 3], [[0.2, 0], [0, 0.2]], size=200)
data3 = np.random.multivariate_normal([2, 4], [[0.3, 0], [0, 0.3]], size=200)
data = np.vstack([data1, data2, data3])

# Create KDE for the bivariate distribution
kde = gaussian_kde(data.T)

# Visualize the KDE
x_grid = np.linspace(-1, 5, 100)  # Define grid range for x
y_grid = np.linspace(-1, 6, 100)  # Define grid range for y
X, Y = np.meshgrid(x_grid, y_grid)
Z = kde([X.ravel(), Y.ravel()]).reshape(X.shape)

# Plot the density
plt.figure(figsize=(8, 6))
plt.contourf(X, Y, Z, levels=50, cmap='viridis')
plt.colorbar(label='Density')
plt.scatter(data[:, 0], data[:, 1], s=10, alpha=0.5, c='red', label='Sample Points')
plt.title('Bivariate Density Estimation')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.show()

# Function defined inside the integral
def f(x, y):
    return x + y  # Example: sum of x and y

# Define the integral with variable upper limits x2 and y2
def integral_solution(limits):
    x1, y1, x2, y2 = limits
    # Calculate the double integral of f(x, y) * p(x, y) over the given limits
    result, _ = dblquad(
        lambda x, y: f(x, y) * kde.evaluate([x, y]),  # Access scalar value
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
