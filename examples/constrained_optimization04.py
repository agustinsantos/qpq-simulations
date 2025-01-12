import numpy as np
import matplotlib.pyplot as plt

# Define the system
def f(x):
    """Objective function"""
    return (x[0] - 1)**2 + 4 * (x[1] - 2)**2

# Define the first constraint
def h1(x):
    """First constraint function: x0 + 2x1 = 5"""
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


def sgd_without_projection_and_lagrange(f, grad_f, h_list, grad_h_list, x0, lambda0, step_x=0.01, step_lambda=0.01, max_iter=500, tol=1e-3):
    """
    Stochastic Gradient Descent (SGD) without projection, adapted for multiple constraints.
    
    Parameters:
    f (function): Objective function.
    grad_f (function): Gradient of the objective function.
    h_list (list of functions): List of constraint functions.
    grad_h_list (function): Gradient function returning list of gradients for the constraints.
    x0 (array-like): Initial guess for x.
    lambda0 (array-like): Initial guesses for the Lagrange multipliers, one for each constraint.
    step_x (float): Step size for updating x.
    step_lambda (float): Step size for updating lambda.
    max_iter (int): Maximum number of iterations.
    tol (float): Tolerance for stopping criteria.
    
    Returns:
    tuple: (x_opt, solutions, iterations, lambda_opt, lambdas)
        - x_opt: Optimal point x.
        - solutions: List of all x values during optimization.
        - iterations: Total number of iterations performed.
        - lambda_opt: Final values of the Lagrange multipliers.
        - lambdas: List of all lambda values during optimization.
    """
    x = np.array(x0, dtype=float)
    lambdas = np.array(lambda0, dtype=float)
    solutions = [x.copy()]
    lambda_history = [lambdas.copy()]

    for iter in range(max_iter):
        # Compute gradients of the objective and constraints
        grad_f_x = grad_f(x)
        grad_h_x = grad_h_list(x, h_list)

        # Update x using the gradients
        grad_lagrange_term = sum(lmb * grad_h_i for lmb, grad_h_i in zip(lambdas, grad_h_x))
        x = x - step_x * (grad_f_x + grad_lagrange_term)

        # Update Lagrange multipliers using gradient ascent
        h_values = np.array([h_func(x) for h_func in h_list])
        lambdas = lambdas + step_lambda * h_values

        # Save progress
        solutions.append(x.copy())
        lambda_history.append(lambdas.copy())

        # Check convergence
        if np.linalg.norm(grad_f_x + grad_lagrange_term) < tol and np.all(np.abs(h_values) < tol):
            break

    return x, solutions, iter + 1, lambdas, lambda_history


def sgd_with_projection_and_lagrange(
    f, grad_f, h_list, grad_h_list, x0, lambda0,
    step_x=0.01, step_lambda=0.01, max_iter=500, tol=1e-3
):
    """
    Stochastic Gradient Descent (SGD) with Projection and Lagrange Multipliers
    for multiple constraints.

    Parameters:
    f (function): Objective function.
    grad_f (function): Gradient of the objective function.
    h_list (list of functions): List of constraint functions.
    grad_h_list (function): Gradient function returning list of gradients for the constraints.
    x0 (array-like): Initial value of x.
    lambda0 (array-like): Initial values of the Lagrange multipliers.
    step_x (float): Learning rate for x.
    step_lambda (float): Learning rate for the Lagrange multipliers.
    max_iter (int): Maximum number of iterations.
    tol (float): Convergence tolerance for gradient and constraint.

    Returns:
    tuple: (x_opt, solutions, iterations, lambda_opt, lambdas)
        - x_opt: Optimal point x.
        - solutions: List of all x values during optimization.
        - iterations: Total number of iterations performed.
        - lambda_opt: Final values of the Lagrange multipliers.
        - lambdas: List of all lambda values during optimization.
    """
    # Initialize variables
    x = np.array(x0, dtype=float)  # Starting point for x
    lamb = np.array(lambda0, dtype=float)  # Starting points for Lagrange multipliers
    solutions = [x.copy()]  # Store the history of x values
    lambdas = [lamb.copy()]  # Store the history of lambda values

    for iter in range(max_iter):
        # 1. Compute the gradient of the Lagrangian: ∇f(x) + Σ(λi * ∇hi(x))
        grad = grad_f(x)
        # Compute gradients of the constraints
        grad_h_x = grad_h_list(x, h_list)

        for i in range(len(h_list)):
            grad += lamb[i] * grad_h_x[i]

        # 2. Update x using the gradient descent step
        x = x - step_x * grad

        # 3. Correct x using the adjustment formulas for each constraint
        for i in range(len(h_list)):
            constraint_violation = h_list[i](x)  # Evaluate the constraint function
            grad_h_value = grad_h_x[i]           # Gradient of the constraint
            grad_h_norm_squared = np.dot(grad_h_value, grad_h_value)

            # Apply adjustment only if the constraint violation is significant
            if np.abs(constraint_violation) > tol and grad_h_norm_squared > 1e-8:
                adjustment = constraint_violation / grad_h_norm_squared
                x = x - grad_h_value * adjustment

        # 4. Update the Lagrange multipliers using gradient ascent
        for i in range(len(h_list)):
            constraint_violation = h_list[i](x)
            lamb[i] = lamb[i] + step_lambda * constraint_violation

        # Save the current solution and multiplier
        solutions.append(x.copy())
        lambdas.append(lamb.copy())

        # 5. Check for convergence: norm of the gradient and all constraint values
        constraint_violations = [np.abs(h_list[i](x)) for i in range(len(h_list))]
        if np.linalg.norm(grad) < tol and max(constraint_violations) < tol:
            break

    # Return the results: optimal x, λ, and optimization history
    return x, solutions, iter, lamb, lambdas


def sgd_with_adam_lagrange(
    f, grad_f, h_list, grad_h_list, x0, lambda0,
    step_x=0.01, beta1=0.9, beta2=0.999, epsilon=1e-8, step_lambda=0.01, max_iter=500, tol=1e-3
):
    """
    Stochastic Gradient Descent (SGD) with ADAM for Lagrange Multipliers
    for multiple constraints.
    
    Parameters:
    f (function): Objective function.
    grad_f (function): Gradient of the objective function.
    h_list (list of functions): List of constraint functions.
    grad_h_list (function): Gradient function returning list of gradients for the constraints.
    x0 (array-like): Initial value of x.
    lambda0 (array-like): Initial values of the Lagrange multipliers.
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
        - lambda_opt: Final values of the Lagrange multipliers.
        - lambdas: List of all lambda values during optimization.
    """
    # Initialize variables
    x = np.array(x0, dtype=float)
    lamb = np.array(lambda0, dtype=float)
    solutions = [x.copy()]
    lambdas = [lamb.copy()]

    # ADAM variables for each lambda
    m = np.zeros(len(h_list))  # First moment estimate for each constraint
    v = np.zeros(len(h_list))  # Second moment estimate for each constraint
    t = 0  # Time step

    for iter in range(max_iter):
        t += 1  # Increment time step

        # 1. Compute gradient of Lagrangian: ∇f(x) + Σ(λi * ∇hi(x)) for all constraints
        grad = grad_f(x)
        # Compute gradients of the constraints
        grad_h_x = grad_h_list(x, h_list)
        for i in range(len(h_list)):
            grad += lamb[i] * grad_h_x[i]

        # 2. Update x using the gradient descent step
        x = x - step_x * grad

        # 3. Adjust x to minimize constraint violations
        for i in range(len(h_list)):
            constraint_violation = h_list[i](x)
            grad_h_value = grad_h_x[i]
            grad_h_norm_squared = np.dot(grad_h_value, grad_h_value)

            if np.abs(constraint_violation) > tol and grad_h_norm_squared > tol:
                adjustment = constraint_violation / grad_h_norm_squared
                x = x - grad_h_value * adjustment

        # 4. Update Lagrange multipliers using ADAM for each constraint
        for i in range(len(h_list)):
            g_t = h_list[i](x)  # Gradient of the Lagrangian w.r.t. λi
            m[i] = beta1 * m[i] + (1 - beta1) * g_t  # Update biased first moment estimate
            v[i] = beta2 * v[i] + (1 - beta2) * (g_t ** 2)  # Update biased second moment estimate
            
            # Bias correction
            m_hat = m[i] / (1 - beta1 ** t)
            v_hat = v[i] / (1 - beta2 ** t)
            
            # ADAM update
            lamb[i] = lamb[i] + step_lambda * m_hat / (np.sqrt(v_hat) + epsilon)

        # Save the current solution and lambda values
        solutions.append(x.copy())
        lambdas.append(lamb.copy())

        # 5. Check for convergence
        grad_norm = np.linalg.norm(grad)
        constraint_violations = [np.abs(h_list[i](x)) for i in range(len(h_list))]

        if grad_norm < tol and max(constraint_violations) < tol:
            break

    return x, solutions, iter, lamb, lambdas

# Visualization function
def plot_trajectories_multiple_constraints(
    solutions_list, labels, constraint_funcs, objective_func, 
    x_range=(-2, 4), y_range=(-2, 4), levels=20
):
    """
    Plots trajectories of optimization algorithms with multiple constraints.

    Parameters:
    - solutions_list (list of lists): Solutions for different methods.
    - labels (list of str): Labels for the trajectories.
    - constraint_funcs (list of functions): List of constraint functions to visualize.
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

    # Plotting trajectories of solutions
    for solutions, label in zip(solutions_list, labels):
        plt.plot([sol[0] for sol in solutions], [sol[1] for sol in solutions], marker='o', label=label)

    # Plotting constraints
    colors = ['orange', 'red', 'green', 'blue', 'purple']
    for i, constraint_func in enumerate(constraint_funcs):
        if callable(constraint_func):
            constraint_vals = constraint_func(x1_vals)
            plt.plot(x1_vals, constraint_vals, color=colors[i % len(colors)], linestyle='--', label=f'Constraint {i+1}')

    plt.title("Trajectories: Optimization Methods with Multiple Constraints")
    plt.xlabel("$x_0$")
    plt.ylabel("$x_1$")
    plt.legend()
    plt.grid(True)
    plt.show()



# Run and visualize
# Constraints
h_list = [h1, h2]

# Initial guess
#x0 = [0, 0]
x0 = np.random.uniform(-2, 3, size=2)
step = 0.12
lambda0 = [0, 0]  # Two Lagrange multipliers
step_lambda = 0.99

x_opt_np, solutions_np, iter_np, lamb_np, lambdas_np = sgd_without_projection_and_lagrange(
    f=f, grad_f=grad_f, h_list=h_list, grad_h_list=grad_h, 
    x0=x0, lambda0=lambda0, 
    step_x=step, step_lambda = step_lambda)

x_opt_p, solutions_p, iter_p, lamb_p, lambdas_p = sgd_with_projection_and_lagrange(
    f=f, grad_f=grad_f, h_list=h_list, grad_h_list=grad_h, 
    x0=x0, lambda0=lambda0, 
    step_x=step, step_lambda = step_lambda)

x_opt_adam, solutions_adam, iter_adam, lamb_adam, lambdas_adam = sgd_with_adam_lagrange(
    f=f, grad_f=grad_f, h_list=h_list, grad_h_list=grad_h, 
    x0=x0, lambda0=lambda0, 
    step_x=step, step_lambda = step_lambda)

print(f"Number of iteraction SGD without={iter_np}, SGD with={iter_p}, ADAM={iter_adam}")
print(f"Solution SGD without={x_opt_np}, SGD with={x_opt_p}, ADAM={x_opt_adam}")


def constraint_1(x):
    return (5 - x) / 2  # Constraint 1

def constraint_2(x):
    return x + 1  # Constraint 2

solutions_list = [solutions_np, solutions_p, solutions_adam]  
labels = ["SGD (No Projection)", "SGD (Projection)", "ADAM"]

plot_trajectories_multiple_constraints(
    solutions_list, labels,
    [constraint_1, constraint_2],
    objective_func=f,
    x_range=(-2, 4), y_range=(-2, 4), levels=20
)
