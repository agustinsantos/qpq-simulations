import numpy as np
import matplotlib.pyplot as plt

# Define the system
def f(x):
    """Objective function"""
    return (x[0] - 1)**2 + 4 * (x[1] - 2)**2

def grad_f(x):
    """Gradient of the objective function"""
    return np.array([2 * (x[0] - 1), 8 * (x[1] - 2)])

def h(x):
    """Constraint function: x0 + 2x1 = 5"""
    return x[0] + 2 * x[1] - 5

def grad_h(x):
    """Gradient of the constraint function"""
    return np.array([1, 2])

# SGD without projection
def sgd_no_projection(f, grad_f,  h, grad_h, x0, step=0.01, decay_rate=0.99, max_iter=500, tol=1e-3):
    """
    Stochastic Gradient Descent (SGD) without projection, updating the step size at each iteration.

    Parameters:
    f (function): Objective function.
    grad_f (function): Gradient of the objective function.
    h (function): Constraint function.
    grad_h (function): Gradient of the constraint function.
    x0 (array-like): Initial guess.
    step (float): Initial step size for SGD.
    decay_rate (float): Decay rate to reduce the step size at each iteration.
    max_iter (int): Maximum number of iterations.
    tol (float): Tolerance for stopping criteria (norm of the gradient and constraint violation).

    Returns:
    list: List of solutions at each step.
    """
    x = np.array(x0, dtype=float)
    solutions = [x.copy()]

    for iter in range(max_iter):
        grad = grad_f(x)
        #x = x - step * grad  # Pure gradient descent step

        # Check and adjust for constraint violations
        constraint_violation = h(x)  # Evaluate the constraint function
        if np.abs(constraint_violation) > tol:
            # Adjust by a penalty term, proportional to the constraint violation
            grad_h_value = grad_h(x)  # Gradient of the constraint
            penalty_adjustment = grad_h_value * (constraint_violation / np.dot(grad_h_value, grad_h_value))
            grad += penalty_adjustment  # Correct the solution to account for the violation

        # Update the solution
        x = x - step * grad  # Perform the gradient descent step

        # Append the updated solution
        solutions.append(x.copy())

        # Adaptive step size: decay the step size
        step *= decay_rate  # Reduce the step size at each iteration

        if np.linalg.norm(grad) < tol and abs(constraint_violation) < tol:
            break

    return x, solutions, iter

# SGD with projection
def sgd_with_projection(f, grad_f, h, grad_h, x0, step=0.01, decay_rate=0.99, max_iter=100, tol=1e-3):
    """
    Stochastic Gradient Descent (SGD) with projection, updating the step size at each iteration.

    Parameters:
    f (function): Objective function.
    grad_f (function): Gradient of the objective function.
    h (function): Constraint function.
    grad_h (function): Gradient of the constraint function.
    x0 (array-like): Initial guess.
    step (float): Initial step size for SGD.
    decay_rate (float): Decay rate to reduce the step size at each iteration.
    max_iter (int): Maximum number of iterations.
    tol (float): Tolerance for stopping criteria (norm of the gradient and constraint violation).

    Returns:
    list: List of solutions at each step.
    """
    x = np.array(x0, dtype=float)
    solutions = [x.copy()]

    for iter in range(max_iter):
        grad = grad_f(x)
        x = x - step * grad  # Gradient descent step

        # Projection onto the constraint: x = x - adjustment
        constraint_violation = h(x)  # Evaluate the constraint function
        if np.abs(constraint_violation) > tol:
            grad_h_value = grad_h(x)  # Gradient of the constraint
            adjustment = h(x) / np.dot(grad_h_value, grad_h_value)
            x = x - grad_h(x) * adjustment
            
        # Append the updated solution
        solutions.append(x.copy())

        # Adaptive step size: decay the step size at each iteration
        step *= decay_rate  # Reduce the step size at each iteration

        if np.linalg.norm(grad) < tol and abs(constraint_violation) < tol:
            break

    return x, solutions, iter

# Initial guess
x0 = [-1, 0]
# Generate random values within a specified range for x0
x0 = np.random.uniform(-2, 3, size=2)

print("Initial guess (random):", x0)

step=0.12


# Solve using both methods
x_opt_sgd_np, solutions_no_proj, iter_np = sgd_no_projection(f, grad_f, h, grad_h, x0, step=step)
x_opt_sgd_p, solutions_proj, iter_p = sgd_with_projection(f, grad_f, h, grad_h, x0, step=step)

print(f"Number of iteraction SGD without={iter_np}, SGD with={iter_p}")
# Visualization
x1_vals = np.linspace(-2, 4, 400)
x2_vals = np.linspace(-2, 4, 400)
X1, X2 = np.meshgrid(x1_vals, x2_vals)
Z = (X1 - 1)**2 + 4 * (X2 - 2)**2

plt.figure(figsize=(10, 8))
plt.contour(X1, X2, Z, levels=20, cmap="viridis", alpha=0.75)

# Plot SGD without projection
plt.plot([sol[0] for sol in solutions_no_proj], [sol[1] for sol in solutions_no_proj], marker='o', color='red', label='SGD (No Projection)')

# Plot SGD with projection
plt.plot([sol[0] for sol in solutions_proj], [sol[1] for sol in solutions_proj], marker='x', color='green', label='SGD (With Projection)')

# Constraint line
x2_constraint = (5 - x1_vals) / 2
plt.plot(x1_vals, x2_constraint, color='orange', linestyle='--', label='Constraint: $x_0 + 2x_1 = 5$')

plt.title("Trajectories: SGD Without Projection vs With Projection")
plt.xlabel("$x_0$")
plt.ylabel("$x_1$")
plt.legend()
plt.grid(True)
plt.show()
