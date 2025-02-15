import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import uniform, beta, gaussian_kde
from scipy.integrate import dblquad
from scipy.optimize import minimize
from datageneration import generate_independent_samples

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
    if (x >= 0 and x <= 1) and (y >= 0 and y <= 1):
        return (beta_x)*x**(beta_x - 1) * (beta_y)*y**(beta_y - 1) # kde.evaluate([x, y])  # Evaluate the probability density at (x, y)
    else:
        return 0
    
# Define the combined constraint function
def combined_constraint(params):
    lambda1, lambda2 = params  # Parameters to optimize
    # Compute the individual constraints
    constraint1 = constrained_tasks_integral(params)
    constraint2 = constraint_effort_integral(params)
    # Combine into a single constraint
    return constraint1 - constraint2 #abs(constraint1) - abs(constraint2)

# Define the double integral with the constraint for tasks
def tasks_integral1(lambda1, lambda2):
    result, _ = dblquad(
        lambda theta2, theta1: tasks1(theta1, theta2) * pi(theta1, theta2),  # Function to integrate
        0, 1,  # Outer integral limits (theta1)
        lambda theta1: max(0, lambda1 * theta1 + lambda2),  lambda theta1: 1  # Inner integral limits (theta2)
    )
    return result

def constrained_tasks_integral(params):
    lambda1, lambda2 = params  # Parameters to optimize
    return (tasks_integral1(lambda1, lambda2) - goal_tasks)**2   # Must be equal to goal_tasks

# Define the constraint integral
def constraint_effort_integral(params):
    lambda1, lambda2 = params  # Parameters to optimize
    # Calculate both integrals
    left_integral = integral_1(lambda1, lambda2)
    right_integral = integral_2(lambda1, lambda2)
    # New constraint: left_integral / (left_integral + right_integral)
    #ratio = left_integral / (left_integral + right_integral)
    ratio = left_integral / right_integral
    
    return (ratio - goal_utils)**2  # Must be equal to goal_utils

# Define the first integral component of the equation
def integral_1(lambda1, lambda2):
    result, _ = dblquad(
        lambda theta2, theta1: effort1(theta1, theta2) * pi(theta1, theta2),  # Inner function
        0, 1,  # Limits of theta1
        lambda theta1: max(0, lambda1 * theta1 + lambda2), lambda theta1: 1 # Limits of theta2 (using psi)
    )
    return result

# Define the second integral component of the equation
def integral_2(lambda1, lambda2):
    result, _ = dblquad(
        lambda theta1, theta2: effort2(theta1, theta2) * pi(theta1, theta2),  # Inner function
        0, 1,  # Limits of theta2
        lambda theta2: max(0, (theta2 - lambda2)/lambda1), lambda theta2: 1,  # Limits of theta1 (using inverse psi)
    )
    return result

# Define the full equation to minimize
# Lagrangian to combine objective function and constraint
def lagrangian(params):
    lambda1, lambda2 = params  # Parameters to optimize
    # Compute integrals
    integral1 = integral_1(lambda1, lambda2)
    integral2 = integral_2(lambda1, lambda2)
    obj_function = integral1 + integral2 
    # Combine into Lagrangian
    function_value = obj_function
    print(f"lambda1={lambda1:.4f}, lambda2={lambda2:.4f}, Objetive={function_value:.4f}")
    return function_value  # Minimize this


# Main function to run the scenarios
if __name__ == "__main__":
    # Parameters for the beta distributions (alpha and beta)
    alpha_x, beta_x = 1, 1  # Parameters for x
    alpha_y, beta_y = 1, 2  # Parameters for y
    print(f"Solution for clusters: {beta_x}, {beta_y}")

    goal_utils = (beta_y + 1)/(beta_x + 1)
    goal_tasks = (beta_y)/(beta_x + beta_y)
    print(f"Theoretical goals Utility: {goal_utils}, Tasks: {goal_tasks}")

    # Generate random samples for x and y
    n_samples = 10000

    output_file = f"./images/deleteme_B({alpha_x},{beta_x})-B({alpha_y},{beta_y})_U{goal_utils}_T{goal_tasks}.png"

    # Scenario 1: Independent with marginals
    #marginals = [uniform(loc=0, scale=1), uniform(loc=0, scale=1)]
    marginals = [beta(alpha_x, beta_x), beta(alpha_y,beta_y)]
    samples = generate_independent_samples(n_samples, marginals)

    # Fit the KDE
    kde = gaussian_kde(samples)

    # Visualize the KDE
    x_grid = np.linspace(0, 1, 100)  # Define grid range for x
    y_grid = np.linspace(0, 1, 100)  # Define grid range for y
    X, Y = np.meshgrid(x_grid, y_grid)
    Z = kde([X.ravel(), Y.ravel()]).reshape(X.shape)

    # Create a joint plot with seaborn
    sns.set_theme(style="whitegrid")

    # Plot
    joint_plot = sns.JointGrid(x=samples[0], y=samples[1], marginal_ticks=True)
    joint_plot.plot_joint(sns.kdeplot, cmap="viridis", levels=50, fill=True)
    joint_plot.plot_marginals(sns.kdeplot, fill=True, color="skyblue", alpha=0.5)

    # Add titles and labels
    joint_plot.set_axis_labels("X (Beta Distribution)", "Y (Beta Distribution)")
    plt.suptitle("Bivariate KDE with Marginal Distributions", y=1.02)
    plt.show()
    
    use_real_constraints = True
    if (use_real_constraints):
        cons = [{'type':'eq', 'fun': lambda params: constrained_tasks_integral(params)},
                {'type':'eq', 'fun': lambda params: constraint_effort_integral(params)}]
    else:
        cons = [{'type': 'eq', 'fun': lambda params: combined_constraint(params)}]

    # Initial guesses for lambda1, lambda2
    initial_guess = [0.80, 0.20]  # [lambda1, lambda2]

    lambda1_optimal, lambda2_optimal = 1, 0
    print(f"Optimal lambda1: {lambda1_optimal}, Optimal lambda2: {lambda2_optimal}")
    # Evaluate objective and constraints at the solution
    obj_value = lagrangian([lambda1_optimal, lambda2_optimal])
    constraint1_value = constrained_tasks_integral([lambda1_optimal, lambda2_optimal])
    constraint2_value = constraint_effort_integral([lambda1_optimal, lambda2_optimal])
    print(f"Optimal lambda1: {lambda1_optimal}, Optimal lambda2: {lambda2_optimal}")
    print(f"Objective value: {obj_value:.8f}")
    print(f"Constraint 1 value: {constraint1_value:.8f}")
    print(f"Constraint 2 value: {constraint2_value:.8f}")

    effort1 = integral_1(lambda1_optimal, lambda2_optimal)
    effort2 = integral_2(lambda1_optimal, lambda2_optimal)
    print(f"Effort 1: {effort1:.8f}, Effort 2: {effort2:.8f}")
    print(f"Effort 1/Effort 2: {effort1/effort2:.8f}, Effort 2/Effort 1: {effort2/effort1:.8f}")
    print(f"%Effort 1: {effort1/obj_value:.8f}, %Effort 2: {effort2/obj_value:.8f}")
    print(f"Tasks 1: {tasks_integral1(lambda1_optimal, lambda2_optimal):.8f}, Tasks 2: { 1 - tasks_integral1(lambda1_optimal, lambda2_optimal):.8f}")
    # Plot the bivariate KDE with solution line
    sns.set_theme(style="whitegrid")

    joint_kde = sns.JointGrid(x=samples[0], y=samples[1], marginal_ticks=True)
    joint_kde.plot_joint(sns.kdeplot, cmap="viridis", levels=50, fill=True)
    joint_kde.plot_marginals(sns.kdeplot, fill=True, color="skyblue", alpha=0.5)
    
    # Add the solution line
    x_vals = np.linspace(0, 1, 100)
    y_vals = lambda1_optimal * x_vals + lambda2_optimal
    joint_kde.ax_joint.plot(x_vals, y_vals, color="red", label="Optimal Line")

    # Labels and legend
    joint_kde.set_axis_labels("X", "Y")
    plt.suptitle("Bivariate KDE with Solution Line", y=1.02)
    plt.legend()
    # Save to file if specified
    if output_file is not None:
        plt.savefig(output_file, dpi=600, bbox_inches="tight")
        print(f"Plot saved to {output_file}")
    else:
        plt.show()
