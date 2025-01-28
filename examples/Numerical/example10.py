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
def tasks1(theta1, theta2):
    return 1  # number of tasks 1

def tasks2(theta1, theta2):
    return 1  # number of tasks 2

def effort1(theta1, theta2):
    return theta1  # effort 1

def effort2(theta1, theta2):
    return theta2  # effort 2

# Define the integrand function inside the double integral
def pi(x, y):
    return kde.evaluate([x, y])  # Evaluate the probability density at (x, y)

# Define the double integral with the constraint for tasks
def constrained_tasks_integral(params):
    lambda1, lambda2 = params  # Parameters to optimize
    result, _ = dblquad(
        lambda theta2, theta1: tasks1(theta1, theta2) * pi(theta1, theta2),  # Function to integrate
        0, 1,  # Outer integral limits (theta1)
        lambda theta1: lambda1 * theta1 + lambda2,  lambda theta1: 1  # Inner integral limits (theta2)
    )
    return result

# Define the constraint integral
def constraint_effort_integral(params):
    lambda1, lambda2 = params  # Parameters to optimize
    # Calculate both integrals
    left_integral = integral_1(lambda1, lambda2)
    right_integral = integral_2(lambda1, lambda2)
    # New constraint: left_integral / (left_integral + right_integral) = 1/2
    ratio = left_integral / (left_integral + right_integral)
    return ratio - 1/2  # Must be equal to 0

# Define the first integral component of the equation
def integral_1(lambda1, lambda2):
    result, _ = dblquad(
        lambda theta2, theta1: effort1(theta1, theta2) * pi(theta1, theta2),  # Inner function
        0, 1,  # Limits of theta1
        lambda theta1: lambda1 * theta1 + lambda2, lambda theta1: 1 # Limits of theta2 (using psi)
    )
    return result

# Define the second integral component of the equation
def integral_2(lambda1, lambda2):
    result, _ = dblquad(
        lambda theta1, theta2: effort2(theta1, theta2) * pi(theta1, theta2),  # Inner function
        0, 1,  # Limits of theta2
        lambda theta2: (theta2 - lambda2)/lambda1, lambda theta2: 1,  # Limits of theta1 (using inverse psi)
    )
    return result

# Define the full equation to minimize
# Lagrangian to combine objective function and constraint
def lagrangian(params):
    lambda1, lambda2 = params  # Parameters to optimize
    # Compute integrals
    obj_function = integral_1(lambda1, lambda2) + integral_2(lambda1, lambda2)
    # Combine into Lagrangian
    function_value = obj_function
    print(f"lambda1={lambda1:.4f}, lambda2={lambda2:.4f}, Objetive={function_value:.4f}")
    return function_value  # Minimize this

cons = [{'type':'eq', 'fun': constrained_tasks_integral},
        {'type':'eq', 'fun': constraint_effort_integral}]

# Initial guesses for lambda1, lambda2
initial_guess = [0.99, 0.1]  # [lambda1, lambda2]

# Solve for the lambda1 that minimizes the equation
solution = minimize(lagrangian, initial_guess, constraints=cons, tol=1e-7)

# Check the result
if solution.success:
    lambda1_optimal = solution.x[0]
    lambda2_optimal = solution.x[1]
    print(f"Optimal lambda1: {lambda1_optimal}")
    print(f"Optimal lambda2: {lambda2_optimal}")
else:
    print("Failed to find a solution.")