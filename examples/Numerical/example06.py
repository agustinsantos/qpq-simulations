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
def pi(x, y):
    return kde.evaluate([x, y])  # Evaluate the probability density at (x, y)

# Define the first integral component of the equation
def integral_1(lambda1):
    result, _ = dblquad(
        lambda theta2, theta1: theta1 * pi(theta1, theta2),  # Inner function
        0, 1,  # Limits of theta1
        lambda theta1: 0, lambda theta1: theta1 + lambda1 # Limits of theta2 (using psi)
    )
    return result

# Define the second integral component of the equation
def integral_2(lambda1):
    result, _ = dblquad(
        lambda theta1, theta2: theta2 * pi(theta1, theta2),  # Inner function
        0, 1,  # Limits of theta2
        lambda theta2: 0, lambda theta2: theta2 - lambda1 # Limits of theta1 (using inverse psi)
    )
    return result

# Define the full equation to minimize
def equation_to_minimize(lambda1):
    if lambda1 <= 0:  # Prevent invalid values for lambda1
        return np.inf
    val = integral_1(lambda1) + integral_2(lambda1)
    print(f"Value of the equation for lambda1={lambda1}: {val}")
    return val**2  # Square of the result as the optimization objective

# Initial guess for lambda1
initial_guess = [0.7]

# Solve for the lambda1 that minimizes the equation
solution = minimize(equation_to_minimize, initial_guess, method="BFGS", tol=1e-7)

if solution.success:
    lambda1_optimal = solution.x[0]
    print(f"Optimal lambda1: {lambda1_optimal}")
else:
    print("Failed to find a solution.")