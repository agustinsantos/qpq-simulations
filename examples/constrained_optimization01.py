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
def sgd_no_projection(f, grad_f, h, grad_h, x0, step=0.01, decay_rate=0.99, max_iter=500, tol=1e-3):
    """
    Stochastic Gradient Descent (SGD) without projection.

    Parameters:
    - f (function): Objective function.
    - grad_f (function): Gradient of the objective function.
    - h (function): Constraint function.
    - grad_h (function): Gradient of the constraint function.
    - x0 (array-like): Initial guess.
    - step (float): Initial step size for SGD.
    - decay_rate (float): Decay rate for step size adjustment.
    - max_iter (int): Maximum number of iterations.
    - tol (float): Tolerance for stopping.

    Returns:
    - np.ndarray: Final solution.
    - list: List of solutions at each step.
    - int: Number of iterations.
    """
    x = np.array(x0, dtype=float)
    solutions = [x.copy()]

    for iter in range(max_iter):
        grad = grad_f(x)
        constraint_violation = h(x)
        
        if np.abs(constraint_violation) > tol:
            grad_h_value = grad_h(x)
            penalty_adjustment = grad_h_value * (constraint_violation / np.dot(grad_h_value, grad_h_value))
            grad += penalty_adjustment
        
        x = x - step * grad
        solutions.append(x.copy())
        step *= decay_rate

        if np.linalg.norm(grad) < tol and abs(constraint_violation) < tol:
            break

    return x, solutions, iter

# SGD with projection
def sgd_with_projection(f, grad_f, h, grad_h, x0, step=0.01, decay_rate=0.99, max_iter=100, tol=1e-3):
    """Same as above but projects solutions onto the feasible set."""
    x = np.array(x0, dtype=float)
    solutions = [x.copy()]

    for iter in range(max_iter):
        grad = grad_f(x)
        x = x - step * grad

        constraint_violation = h(x)
        if np.abs(constraint_violation) > tol:
            grad_h_value = grad_h(x)
            adjustment = constraint_violation / np.dot(grad_h_value, grad_h_value)
            x = x - grad_h(x) * adjustment

        solutions.append(x.copy())
        step *= decay_rate

        if np.linalg.norm(grad) < tol and abs(constraint_violation) < tol:
            break

    return x, solutions, iter

# ADAM Optimizer
def adam_optimizer(f, grad_f, h, grad_h, x0, step=0.01, beta1=0.9, beta2=0.999, eps=1e-8, max_iter=500, tol=1e-3):
    """
    Implements the ADAM optimization algorithm.

    Parameters:
    - Same as SGD, with additional ADAM-specific parameters.

    Returns:
    - np.ndarray: Final solution.
    - list: List of solutions at each step.
    - int: Number of iterations.
    """
    x = np.array(x0, dtype=float)
    solutions = [x.copy()]
    m = np.zeros_like(x)
    v = np.zeros_like(x)

    for iter in range(1, max_iter + 1):
        grad = grad_f(x)
        constraint_violation = h(x)
        
        if np.abs(constraint_violation) > tol:
            grad_h_value = grad_h(x)
            penalty_adjustment = grad_h_value * (constraint_violation / np.dot(grad_h_value, grad_h_value))
            grad += penalty_adjustment
        
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * (grad**2)
        m_hat = m / (1 - beta1**iter)
        v_hat = v / (1 - beta2**iter)
        x = x - step * m_hat / (np.sqrt(v_hat) + eps)
        solutions.append(x.copy())

        if np.linalg.norm(grad) < tol and abs(constraint_violation) < tol:
            break

    return x, solutions, iter

# Visualization function
def plot_trajectories(solutions_list, labels, constraint_func, objective_func, x_range=(-2, 4), y_range=(-2, 4), levels=20):
    """
    Plots trajectories of optimization algorithms.

    Parameters:
    - solutions_list (list of lists): Solutions for different methods.
    - labels (list of str): Labels for the trajectories.
    - constraint_func (function): Constraint to visualize.
    - objective_func (function): Objective function.
    - x_range (tuple): Range for x-axis.
    - y_range (tuple): Range for y-axis.
    - levels (int): Number of contour levels.
    """
    x1_vals = np.linspace(*x_range, 400)
    x2_vals = np.linspace(*y_range, 400)
    X1, X2 = np.meshgrid(x1_vals, x2_vals)
    Z = objective_func([X1, X2])

    plt.figure(figsize=(10, 8))
    plt.contour(X1, X2, Z, levels=levels, cmap="viridis", alpha=0.75)

    for solutions, label in zip(solutions_list, labels):
        plt.plot([sol[0] for sol in solutions], [sol[1] for sol in solutions], marker='o', label=label)

    x2_constraint = (5 - x1_vals) / 2
    plt.plot(x1_vals, x2_constraint, color='orange', linestyle='--', label='Constraint: $x_0 + 2x_1 = 5$')

    plt.title("Trajectories: Optimization Methods")
    plt.xlabel("$x_0$")
    plt.ylabel("$x_1$")
    plt.legend()
    plt.grid(True)
    plt.show()

# Run and visualize
x0 = np.random.uniform(-2, 3, size=2)
step = 0.12

x_opt_np, solutions_np, iter_np = sgd_no_projection(f, grad_f, h, grad_h, x0, step=step)
x_opt_p, solutions_p, iter_p = sgd_with_projection(f, grad_f, h, grad_h, x0, step=step)
x_opt_adam, solutions_adam, iter_adam = adam_optimizer(f, grad_f, h, grad_h, x0, step=step)

print(f"Number of iteraction SGD without={iter_np}, SGD with={iter_p}, ADAM={iter_adam}")
print(f"Solution SGD without={x_opt_np}, SGD with={x_opt_p}, ADAM={x_opt_adam}")

plot_trajectories(
    [solutions_np, solutions_p, solutions_adam],
    ["SGD (No Projection)", "SGD (Projection)", "ADAM"],
    constraint_func=h,
    objective_func=lambda x: (x[0] - 1)**2 + 4 * (x[1] - 2)**2
)
