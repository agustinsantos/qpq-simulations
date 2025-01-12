import numpy as np
import matplotlib.pyplot as plt

# Define the system
def f(x):
    """Objective function"""
    return (x[0] - 1)**2 + 4 * (x[1] - 2)**2

def h(x):
    """Constraint function: x0 + 2x1 = 5"""
    return x[0] + 2 * x[1] - 5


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

def grad_h(x, f_const=h, epsilon=1e-5):
    """
    Compute the gradient of the constraint function h using central differences.
    
    Parameters:
    x (numpy.ndarray): Point at which to evaluate the gradient.
    h (function): The constraint function.
    epsilon (float): Small perturbation for numerical differentiation.

    Returns:
    numpy.ndarray: Gradient of h at x.
    """
    grad = np.zeros_like(x)
    for i in range(len(x)):
        x_forward = x.copy()
        x_backward = x.copy()
        x_forward[i] += epsilon
        x_backward[i] -= epsilon
        grad[i] = (f_const(x_forward) - f_const(x_backward)) / (2 * epsilon)
    return grad


def sgd_without_projection_and_lagrange(f, grad_f, h, grad_h, x0, lambda0, step_x=0.01, step_lambda=0.01, max_iter=500, tol=1e-3):
    """
    Stochastic Gradient Descent (SGD) with Lagrange Multipliers.

    Parameters:
    f (function): Objective function.
    grad_f (function): Gradient of the objective function.
    h (function): Constraint function.
    grad_h (function): Gradient of the constraint function.
    x0 (array-like): Initial guess for x.
    lambda0 (float): Initial guess for the Lagrange multiplier.
    step_x (float): Step size for updating x.
    step_lambda (float): Step size for updating lambda.
    max_iter (int): Maximum number of iterations.
    tol (float): Tolerance for stopping criteria.

    Returns:
    tuple: (x_opt, solutions, iterations, lambda_opt, lambdas)
        - x_opt: Optimal point x.
        - solutions: List of all x values during optimization.
        - iterations: Total number of iterations performed.
        - lambda_opt: Final value of the Lagrange multiplier.
        - lambdas: List of all lambda values during optimization.
    """
    x = np.array(x0, dtype=float)
    lamb = lambda0
    solutions = [x.copy()]
    lambdas = [lamb]

    for iter in range(max_iter):
        # Gradient updates
        grad = grad_f(x) + lamb * grad_h(x)  # Include Lagrange term
        x = x - step_x * grad  # Update x

        # Lagrange multiplier update (gradient ascent on lambda)
        lamb = lamb + step_lambda * h(x)

        # Save solutions
        solutions.append(x.copy())
        lambdas.append(lamb)

        # Check convergence
        if np.linalg.norm(grad) < tol and np.abs(h(x)) < tol:
            break

    return x, solutions, iter, lamb, lambdas

def sgd_with_projection_and_lagrange(
    f, grad_f, h, grad_h, x0, lambda0,
    step_x=0.01, step_lambda=0.01, max_iter=500, tol=1e-3
):
    """
    Stochastic Gradient Descent (SGD) with Projection and Lagrange Multipliers.
    
    Parameters:
    f (function): Objective function.
    grad_f (function): Gradient of the objective function.
    h (function): Constraint function.
    grad_h (function): Gradient of the constraint function.
    x0 (array-like): Initial value of x.
    lambda0 (float): Initial value of the Lagrange multiplier.
    step_x (float): Learning rate for x.
    step_lambda (float): Learning rate for the Lagrange multiplier.
    max_iter (int): Maximum number of iterations.
    tol (float): Convergence tolerance for gradient and constraint.
    
    Returns:
    tuple: (x_opt, solutions, iterations, lambda_opt, lambdas)
        - x_opt: Optimal point x.
        - solutions: List of all x values during optimization.
        - iterations: Total number of iterations performed.
        - lambda_opt: Final value of the Lagrange multiplier.
        - lambdas: List of all lambda values during optimization.
    """
    # Initialize variables
    x = np.array(x0, dtype=float)  # Starting point for x
    lamb = lambda0  # Starting point for Lagrange multiplier
    solutions = [x.copy()]  # Store the history of x values
    lambdas = [lamb]  # Store the history of lambda values

    for iter in range(max_iter):
        # 1. Compute the gradient of the Lagrangian: ∇f(x) + λ∇h(x)
        grad = grad_f(x)
        
        # 2. Update x using the gradient descent step
        x = x - step_x * grad
        
        # 3. Correct x using the adjustment formula
        constraint_violation = h(x)  # Evaluate the constraint function
        grad_h_value = grad_h(x)  # Gradient of the constraint
        grad_h_norm_squared = np.dot(grad_h_value, grad_h_value)
        
        # Apply adjustment only if the constraint violation is significant
        if np.abs(constraint_violation) > tol and grad_h_norm_squared > 1e-8:
            adjustment = constraint_violation / grad_h_norm_squared
            x = x - grad_h_value * adjustment
        
        # 4. Update the Lagrange multiplier using gradient ascent
        lamb = lamb + step_lambda * constraint_violation
        
        # Save the current solution and multiplier
        solutions.append(x.copy())
        lambdas.append(lamb)

        # 5. Check for convergence: norm of the gradient and constraint value
        if np.linalg.norm(grad) < tol and np.abs(constraint_violation) < tol:
            break

    # Return the results: optimal x, λ, and optimization history
    return x, solutions, iter, lamb, lambdas

# ADAM Optimizer
def sgd_with_adam_lagrange(
    f, grad_f, h, grad_h, x0, lambda0,
    step_x=0.01, beta1=0.9, beta2=0.999, epsilon=1e-8, step_lambda=0.01, max_iter=500, tol=1e-3
):
    """
    Stochastic Gradient Descent (SGD) with ADAM for Lagrange Multipliers.
    
    Parameters:
    f (function): Objective function.
    grad_f (function): Gradient of the objective function.
    h (function): Constraint function.
    grad_h (function): Gradient of the constraint function.
    x0 (array-like): Initial value of x.
    lambda0 (float): Initial value of the Lagrange multiplier.
    step_x (float): Learning rate for x.
    step_lambda (float): Learning rate for lambda.
    beta1 (float): Exponential decay rate for the first moment estimate in ADAM.
    beta2 (float): Exponential decay rate for the second moment estimate in ADAM.
    epsilon (float): Small constant for numerical stability in ADAM.
    max_iter (int): Maximum number of iterations.
    tol (float): Convergence tolerance for gradient and constraint.
    
    Returns:
    tuple: (x_opt, solutions, iterations, lambda_opt, lambdas)
        - x_opt: Optimal point x.
        - solutions: List of all x values during optimization.
        - iterations: Total number of iterations performed.
        - lambda_opt: Final value of the Lagrange multiplier.
        - lambdas: List of all lambda values during optimization.
    """
    # Initialize variables
    x = np.array(x0, dtype=float)
    lamb = lambda0
    solutions = [x.copy()]
    lambdas = [lamb]

    # ADAM variables for lambda
    m = 0  # First moment estimate
    v = 0  # Second moment estimate
    t = 0  # Time step

    for iter in range(max_iter):
        t += 1  # Increment time step

        # 1. Compute gradient of Lagrangian: ∇f(x) + λ∇h(x)
        grad = grad_f(x)
        
        # 2. Update x using the gradient descent step
        x = x - step_x * grad
        
        # 3. Adjust x to minimize constraint violation
        constraint_violation = h(x)
        grad_h_value = grad_h(x)
        grad_h_norm_squared = np.dot(grad_h_value, grad_h_value)

        if np.abs(constraint_violation) > tol and grad_h_norm_squared > 1e-8:
            adjustment = constraint_violation / grad_h_norm_squared
            x = x - grad_h_value * adjustment

        # 4. Update Lagrange multiplier using ADAM
        g_t = constraint_violation  # Gradient of the Lagrangian w.r.t. lambda
        m = beta1 * m + (1 - beta1) * g_t  # Update biased first moment estimate
        v = beta2 * v + (1 - beta2) * (g_t ** 2)  # Update biased second moment estimate
        
        # Bias correction
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        
        # ADAM update
        lamb = lamb + step_lambda * m_hat / (np.sqrt(v_hat) + epsilon)

        # Save the current solution and lambda
        solutions.append(x.copy())
        lambdas.append(lamb)

        # 5. Check for convergence
        if np.linalg.norm(grad) < tol and np.abs(constraint_violation) < tol:
            break

    return x, solutions, iter, lamb, lambdas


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
lambda0 = 10
step_lambda = 0.99

x_opt_np, solutions_np, iter_np, lamb_np, lambdas_np = sgd_without_projection_and_lagrange(f, grad_f, h, grad_h, x0, lambda0, step_x=step, step_lambda = step_lambda)
x_opt_p, solutions_p, iter_p, lamb_p, lambdas_p = sgd_with_projection_and_lagrange(f, grad_f, h, grad_h, x0, lambda0, step_x=step, step_lambda = step_lambda)
x_opt_adam, solutions_adam, iter_adam, lamb_adam, lambdas_adam = sgd_with_adam_lagrange(f, grad_f, h, grad_h, x0, lambda0, step_x=step, step_lambda = step_lambda)

print(f"Number of iteraction SGD without={iter_np}, SGD with={iter_p}, ADAM={iter_adam}")
print(f"Solution SGD without={x_opt_np}, SGD with={x_opt_p}, ADAM={x_opt_adam}")

plot_trajectories(
    [solutions_np, solutions_p, solutions_adam],
    ["SGD (No Projection)", "SGD (Projection)", "ADAM"],
    constraint_func=h,
    objective_func=lambda x: (x[0] - 1)**2 + 4 * (x[1] - 2)**2
)
