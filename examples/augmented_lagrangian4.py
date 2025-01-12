import numpy as np
import matplotlib.pyplot as plt



# Define the system to optimize
def f(x):
    """Objective function"""
    return (x[0] - 1)**2 + 4 * (x[1] - 2)**2

def h1(x):
    """First Constraint function: x0 + 2x1 = 5"""
    return x[0] + 2 * x[1] - 5

# Define the second constraint
def h2(x):
    """Second constraint: x1 - x0 = 1"""
    return x[1] - x[0] - 1

# Compute the gradient of the objective function f using central differences.
def grad_f(x, f_obj=f, epsilon=1e-5):
    """
    Compute the gradient of the objective function f using central differences.
    
    Parameters:
    x (numpy.ndarray): Point at which to evaluate the gradient.
    f_obj (function): The objective function.
    epsilon (float): Small perturbation for numerical differentiation.

    Returns:
    numpy.ndarray: Gradient of f at x.
    """
    grad = np.zeros_like(x)
    for i in range(len(x)):
        x_forward = x.copy()
        x_backward = x.copy()
        x_forward[i] += epsilon
        x_backward[i] -= epsilon
        grad[i] = (f_obj(x_forward) - f_obj(x_backward)) / (2 * epsilon)
    return grad

# Compute the gradient of the constraint function h using central differences.
def grad_h(x, h_list, epsilon=1e-5):
    """
    Compute the gradient of a list of constraint functions using central differences.
    
    Parameters:
    x (numpy.ndarray): Point at which to evaluate the gradients.
    h_list (list of functions): List of constraint functions.
    epsilon (float): Small perturbation for numerical differentiation.

    Returns:
    list of numpy.ndarray: List of gradients for each constraint at x.
    """
    gradients = []
    for h_func in h_list:
        grad = np.zeros_like(x)
        for i in range(len(x)):
            x_forward = x.copy()
            x_backward = x.copy()
            x_forward[i] += epsilon
            x_backward[i] -= epsilon
            grad[i] = (h_func(x_forward) - h_func(x_backward)) / (2 * epsilon)
        gradients.append(grad)
    return gradients

# ALM implementation (unchanged from earlier)
def augmented_lagrangian(f, grad_f, h_list, grad_h, x0, mu=10, beta=1.3, tol=1e-5, max_iter=1000):
    x = np.array(x0, dtype=float)
    lambdas = np.zeros(len(h_list))  # Initial Lagrange multipliers for all constraints
    k = 0
    solutions = [x.copy()]

    while k < max_iter:
        # Define the Lagrangian
        def lagrangian(x):
            penalty = sum(lambdas[i] * h_func(x) + (mu / 2) * h_func(x)**2 for i, h_func in enumerate(h_list))
            return f(x) + penalty

        # Gradient of the augmented Lagrangian
        def grad_lagrangian(x):
            grad_penalty = sum(
                lambdas[i] * grad + mu * h_list[i](x) * grad
                for i, grad in enumerate(grad_h(x, h_list))
            )
            return grad_f(x) + grad_penalty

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

        # Check constraint satisfaction
        constraint_violations = np.array([np.abs(h_func(x)) for h_func in h_list])
        if np.all(constraint_violations < tol) and np.linalg.norm(grad) < tol:
            break

        # Update multipliers and penalty parameter
        for i in range(len(h_list)):
            lambdas[i] += mu * h_list[i](x)
        mu *= beta

        # Scale penalty parameter mu carefully
        #mu = min(mu, 50)

        k += 1

    return x, lambdas, solutions

# SGD with projection implementation
def sgd_with_projection(f, grad_f, h_list, grad_h, x0, step=0.01, tol=1e-5, max_iter=1000):
    """
    Stochastic Gradient Descent (SGD) with projection for multiple constraints.

    Parameters:
    f (function): Objective function.
    grad_f (function): Gradient of the objective function.
    h_list (list of functions): List of constraint functions.
    grad_h (function): Gradient computation for constraints.
    x0 (array-like): Initial guess.
    step (float): Step size for SGD.
    tol (float): Tolerance for stopping criteria.
    max_iter (int): Maximum number of iterations.

    Returns:
    tuple: Final solution and list of intermediate solutions.
    """
    x = np.array(x0, dtype=float)
    solutions = [x.copy()]

    for k in range(max_iter):
        grad = grad_f(x)
        x = x - step * grad # Gradient descent step

        # Projection onto all constraints
        for i, h in enumerate(h_list):
            grad_hi = grad_h(x, [h])[0]  # Gradient of the i-th constraint
            adjustment = grad_hi * (h(x) / np.dot(grad_hi, grad_hi)) if np.dot(grad_hi, grad_hi) > 1e-10 else 0
            x -= adjustment

        solutions.append(x.copy())

        # Stopping criteria: check gradients and constraints
        constraint_violations = np.array([np.abs(h(x)) for h in h_list])
        if np.linalg.norm(grad) < tol and np.all(constraint_violations < tol):
            break

    return x, solutions

# SGD without projection
def sgd_no_projection(f, grad_f, h_list, grad_h, x0, step=0.01, tol=1e-5, max_iter=1000):
    """
    Stochastic Gradient Descent (SGD) without projection for multiple constraints.

    Parameters:
    f (function): Objective function.
    grad_f (function): Gradient of the objective function.
    h_list (list of functions): List of constraint functions.
    grad_h (function): Gradient computation for constraints.
    x0 (array-like): Initial guess.
    step (float): Step size for SGD.
    tol (float): Tolerance for stopping criteria.
    max_iter (int): Maximum number of iterations.

    Returns:
    tuple: Final solution and list of intermediate solutions.
    """
    x = np.array(x0, dtype=float)
    solutions = [x.copy()]

    for _ in range(max_iter):
        grad = grad_f(x)
        x = x - step * grad  # Pure gradient descent step
        
        # Check and adjust for constraint violations
        for i, h in enumerate(h_list):
            constraint_violation = h(x)
            if np.abs(constraint_violation) > tol:
                # Adjust by penalty, similar to a soft projection approach
                grad_hi = grad_h(x, [h])[0]  # Gradient of the i-th constraint
                penalty_adjustment = grad_hi if np.dot(grad_hi, grad_hi) > 1e-10 else 0
                x -= penalty_adjustment

        solutions.append(x.copy())

        if np.linalg.norm(grad) < tol and abs(h(x)) < tol:
            break

    return x, solutions


# List of constraints
h_list = [h1, h2]
# Initial guess
x0 = [2, 0]

# Solve using ALM and SGD
x_opt_alm, lambda_opt, solutions_alm = augmented_lagrangian(f, grad_f, h_list, grad_h, x0)
x_opt_sgd_p, solutions_sgd_p = sgd_with_projection(f, grad_f, h_list, grad_h, x0)
x_opt_sgd_np, solutions_sgd_np = sgd_no_projection(f, grad_f, h_list, grad_h, x0)

# Visualization
x1_vals = np.linspace(-1, 4, 400)
x2_vals = np.linspace(-1, 4, 400)
X1, X2 = np.meshgrid(x1_vals, x2_vals)
Z = (X1 - 1)**2 + 4 * (X2 - 2)**2

plt.figure(figsize=(10, 8))
plt.contour(X1, X2, Z, levels=20, cmap="viridis", alpha=0.75)

# Plot the ALM solution path
#plt.plot([sol[0] for sol in solutions_alm], [sol[1] for sol in solutions_alm], marker='o', color='green', label='ALM Path')
#plt.scatter(solutions_alm[-1][0], solutions_alm[-1][1], color='green', label='ALM Solution', zorder=5)

# Plot the SGD with projection solution path
plt.plot([sol[0] for sol in solutions_sgd_p], [sol[1] for sol in solutions_sgd_p], marker='x', color='purple', label='SGD W. Proj Path')
plt.scatter(solutions_sgd_p[-1][0], solutions_sgd_p[-1][1], color='purple', label='SGD Solution', zorder=5)

# Plot the SGD without projection solution path
#plt.plot([sol[0] for sol in solutions_sgd_np], [sol[1] for sol in solutions_sgd_np], marker='x', color='red', label='SGD Path')
#plt.scatter(solutions_sgd_np[-1][0], solutions_sgd_np[-1][1], color='red', label='SGD Solution', zorder=5)

# Constraint lines
#x2_constraint = (5 - x1_vals) / 2
#plt.plot(x1_vals, x2_constraint, color='orange', linestyle='--', label='Constraint: $x_0 + 2x_1 = 5$')

for i, h in enumerate(h_list):
    # For each constraint, solve for x2 based on the constraint function
    if len(x1_vals) > 0:
         # Calculate x2 based on the constraint equations
        if i == 0:
            x2_vals = (5 - x1_vals) / 2  # This represents the solution for constraint h1(x)
        if i == 1:  # For the second constraint x1 = x0 + 1
            x2_vals = x1_vals + 1
        plt.plot(x1_vals, x2_vals, label=f'Constraint {i + 1}: {h.__doc__}')    

plt.title("Solution Paths: ALM vs SGD with/without Projection")
plt.xlabel("$x_0$")
plt.ylabel("$x_1$")
plt.legend()
plt.grid(True)
plt.show()
