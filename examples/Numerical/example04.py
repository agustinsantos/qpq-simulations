import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import beta, gaussian_kde
from scipy.integrate import dblquad
from scipy.optimize import minimize

# Parameters for the beta distributions (alpha and beta)
alpha_x, beta_x = 1, 1  # Parameters for x
alpha_y, beta_y = 1, 1  # Parameters for y

# Generate random samples for x and y
n_samples = 10000
x_samples = beta.rvs(alpha_x, beta_x, size=n_samples)  # Beta distribution for x
y_samples = beta.rvs(alpha_y, beta_y, size=n_samples)  # Beta distribution for y

# Combine x and y to create a bivariate dataset
data = np.vstack([x_samples, y_samples])

# Fit the KDE
kde = gaussian_kde(data)

# Visualize the KDE
x_grid = np.linspace(0, 1, 100)  # Define grid range for x
y_grid = np.linspace(0, 1, 100)  # Define grid range for y
X, Y = np.meshgrid(x_grid, y_grid)
Z = kde([X.ravel(), Y.ravel()]).reshape(X.shape)

# Create a joint plot with seaborn
sns.set_theme(style="whitegrid")

# Plot
joint_plot = sns.JointGrid(x=x_samples, y=y_samples, marginal_ticks=True)
joint_plot.plot_joint(sns.kdeplot, cmap="viridis", levels=50, fill=True)
joint_plot.plot_marginals(sns.kdeplot, fill=True, color="skyblue", alpha=0.5)

# Add titles and labels
joint_plot.set_axis_labels("X (Beta Distribution)", "Y (Beta Distribution)")
plt.suptitle("Bivariate KDE with Marginal Distributions", y=1.02)
plt.show()

# Function defined inside the integral
def tasks1(x, y):
    return 1  # number of tasks

def effort1(x, y):
    return x  # effort

# Define the integral with variable upper limits x2 and y2
def integral_solution(limits):
    x1, y1, x2, y2 = limits
    # Calculate the double integral of f(x, y) * p(x, y) over the given limits
    result1, _ = dblquad(
        lambda x, y: tasks1(x, y) * kde.evaluate([x, y]),
        y1, y2,  # Integration limits for x
        lambda _: x1, lambda _: x2  # Integration limits for y
    )
    return result1

# Objective function to find x2 and y2 that satisfy the equation
def equation_to_solve(upper_limits):
    y2 = upper_limits
    x1, x2, y1 = 0, 1, 0 # Known limits
    C_target = 0.9  # Desired value of the integral
    # Return the difference between the integral result and the target value
    integral_val = integral_solution([x1, y1, x2, y2])
    rst = integral_val - C_target
    print(f"Integral value: {integral_val} with parameters: {[x1, y1, x2, y2]}, rst={rst}")
    return rst*rst

# Initial guess for x2 and y2
initial_guess = 0.5

# Solve for the upper limits x2 and y2
solution = minimize(equation_to_solve, initial_guess, method="BFGS", tol=1e-7)


if solution.success:
    y2_sol = solution.x
    #print(f"Solution {solution}")
    print(f"Found limits: y2={y2_sol}")
else:
    print("Failed to find a solution.")
