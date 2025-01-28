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

# Define the integrand function inside the double integral
def integrand(x, y):
    return tasks1(x, y) * kde.evaluate([x, y])  # Evaluate the probability density at (x, y)

# Define the double integral with variable upper limit lambda1
def integral_solution(lambda1):
    # Calculate the double integral with the specified limits
    result, _ = dblquad(
        lambda y, x: integrand(x, y),  # Function to integrate
        0, 1,  # Outer integral limits (x-axis)
        lambda x: 0, lambda x: lambda1 * x  # Inner integral limits (y-axis)
    )
    return result

# Objective function to find lambda1
def equation_to_solve(lambda1):
    C_target = 0.5  # Desired target value for the double integral
    integral_val = integral_solution(lambda1[0])  # Calculate the integral with lambda1
    rst = integral_val - C_target  # Difference between the computed and target values
    print(f"Integral value: {integral_val} with lambda1={lambda1[0]}, rst={rst}")
    return rst**2  # Square of the difference as the optimization objective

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
