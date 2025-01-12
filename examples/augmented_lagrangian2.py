import numpy as np
import matplotlib.pyplot as plt

# Define the new system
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

# ALM implementation (unchanged from earlier)
def augmented_lagrangian(f, grad_f, h, grad_h, x0, mu=10, beta=1.3, tol=1e-5, max_iter=1000):
    x = np.array(x0, dtype=float)
    lambd = 0.0  # Initial Lagrange multiplier
    k = 0
    solutions = [x.copy()]

    while k < max_iter:
        def lagrangian(x):
            return f(x) + lambd * h(x) + (mu / 2) * h(x)**2

        # Augmented Lagrangian gradient
        def grad_lagrangian(x):
            return grad_f(x) + lambd * grad_h(x) + mu * h(x) * grad_h(x)

        grad = grad_lagrangian(x)
        step = 1e-2
        for _ in range(100):
            grad = grad_lagrangian(x)
            if (np.linalg.norm(grad) < 50000):
                x = x - step * grad
            else:
                print("El gradiente es demasiado alto!")
                break

        solutions.append(x.copy())

        # Check for constraint satisfaction
        constraint_violation = np.abs(h(x))
        if constraint_violation < tol and np.linalg.norm(grad) < tol:
            break
    
        lambd += mu * h(x)
        mu *= beta

        # Scale penalty parameter mu carefully
        #mu = min(mu, 50)

        k += 1

    return x, lambd, solutions, k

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
x0 = [2, 0]
# Generate random values within a specified range for x0
x0 = np.random.uniform(-2, 3, size=2)

print("Initial guess (random):", x0)

step=0.12

# Solve using ALM and SGD
x_opt_alm, lambda_opt, solutions_alm, iter_alm = augmented_lagrangian(f, grad_f, h, grad_h, x0)
x_opt_sgd_p, solutions_sgd_p, iter_p = sgd_with_projection(f, grad_f, h, grad_h, x0, step=step)
x_opt_sgd_np, solutions_sgd_np, iter_np = sgd_no_projection(f, grad_f, h, grad_h, x0, step=step)

print(f"Number of iteraction ALM={iter_alm}, SGD without={iter_np}, SGD with={iter_p}")

# Visualization
x1_vals = np.linspace(0, 3, 400)
x2_vals = np.linspace(-0.5, 3, 400)
X1, X2 = np.meshgrid(x1_vals, x2_vals)
Z = (X1 - 1)**2 + 4 * (X2 - 2)**2

plt.figure(figsize=(10, 8))
plt.contour(X1, X2, Z, levels=20, cmap="viridis", alpha=0.75)

# Plot the ALM solution path
plt.plot([sol[0] for sol in solutions_alm], [sol[1] for sol in solutions_alm], marker='o', color='green', label='ALM Path')
plt.scatter(solutions_alm[-1][0], solutions_alm[-1][1], color='green', label='ALM Solution', zorder=5)

# Plot the SGD with projection solution path
plt.plot([sol[0] for sol in solutions_sgd_p], [sol[1] for sol in solutions_sgd_p], marker='x', color='purple', label='SGD W. Proj Path')
plt.scatter(solutions_sgd_p[-1][0], solutions_sgd_p[-1][1], color='purple', label='SGD Solution', zorder=5)

# Plot the SGD without projection solution path
plt.plot([sol[0] for sol in solutions_sgd_np], [sol[1] for sol in solutions_sgd_np], marker='x', color='red', label='SGD Path')
plt.scatter(solutions_sgd_np[-1][0], solutions_sgd_np[-1][1], color='red', label='SGD Solution', zorder=5)

# Constraint line
x2_constraint = (5 - x1_vals) / 2
plt.plot(x1_vals, x2_constraint, color='orange', linestyle='--', label='Constraint: $x_0 + 2x_1 = 5$')

plt.title("Solution Paths: ALM vs SGD with Projection")
plt.xlabel("$x_0$")
plt.ylabel("$x_1$")
plt.legend()
plt.grid(True)
plt.show()
