import numpy as np
import hashlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.animation as animation

# Define the system
class OptimizationSystemWithNoise:
    def __init__(self, mean=0, std_dev=0.1, step_size=1e-5):
        """
        Initialization for Optimization with Noise.

        Parameters:
        mean (float): Mean of the noise distribution (default 0).
        std_dev (float): Standard deviation of the noise distribution (default 0.1).
        step_size (float): Step size for gradient calculation (default 1e-5).
        """
        self.mean = mean
        self.std_dev = std_dev
        self.step_size = step_size
        self.constraints = [self.h1, self.h2]
        self.inverse_constraints = [self.inverse_h1, self.inverse_h2]
    
    @staticmethod
    def set_determinist_seed_from_value(value):
        """
        Generates a deterministic random seed from the given value.

        Args:
            value (any): A value (e.g., list, array) that will be used to generate a seed.

        Returns:
            int: A deterministic seed based on the input value.
        """
        # Convert the value to a byte representation
        combined = np.array(value).tobytes()
        # Compute a hash of the combined byte data
        hash_digest = hashlib.sha256(combined).hexdigest()
        # Convert the first 16 characters of the hash into an integer within the valid seed range
        seed = int(hash_digest[:16], 16) % (2**32)  # First 16 characters of hash, modulo 2^32
        # Set the seed for the random number generator
        np.random.seed(seed)
        return seed
    
    def add_noise(self, value, x):
        """Adds Gaussian noise to a given value."""
        #self.set_determinist_seed_from_value(x)
        noise = np.random.normal(self.mean, self.std_dev)
        return value + noise

    def f(self, x):
        """
        Objective function: (x0 - 1)**2 + 4 * (x1 - 2)**2
        
        Parameters:
        x (list or ndarray): Point at which to evaluate the objective function.
        
        Returns:
        float: The objective function value with noise.
        """
        value = (x[0] - 1)**2 + 4 * (x[1] - 2)**2
        return self.add_noise(value, x)

    def h1(self, x):
        """
        First constraint: x0 + 2*x1 - 5
        
        Parameters:
        x (list or ndarray): Point at which to evaluate the first constraint function.
        
        Returns:
        float: The value of the first constraint function with noise.
        """
        value = x[0] + 2 * x[1] - 5
        return self.add_noise(value, x)

    def h2(self, x):
        """
        Second constraint: x1 - x0 - 1
        
        Parameters:
        x (list or ndarray): Point at which to evaluate the second constraint function.
        
        Returns:
        float: The value of the second constraint function with noise.
        """
        value = x[1] - x[0] - 1
        return self.add_noise(value, x)

    def evaluate_objective(self, x):
        """
        Evaluate the objective function at a given point.
        
        Parameters:
        x (list or ndarray): The point at which to evaluate the objective function.
        
        Returns:
        float: The noisy value of the objective function.
        """
        return self.f(x)

    def evaluate_constraints(self, x):
        """
        Evaluate a list of constraint functions at a given point.
        
        Parameters:
        x (list or ndarray): The point at which to evaluate the constraints.
        
        Returns:
        list: The noisy values of all constraint functions.
        """
        return [self.add_noise(c(x)) for c in self.constraints]

    def inverse_h1(self, x0_value):
        """
        Calculates the inverse of the first constraint h1: x0 + 2*x1 = 5
        
        For h1(x): x1 = (5 - x0)/2.
        
        Parameters:
        x0_value (float): The value of x0.
        
        Returns:
        float: The corresponding value of x1 for the given x0.
        """
        return (5 - x0_value) / 2.0

    def inverse_h2(self, x0_value):
        """
        Calculates the inverse of the second constraint h2: x1 - x0 = 1
        
        For h2(x): x1 = x0 + 1.
        
        Parameters:
        x0_value (float): The value of x0.
        
        Returns:
        float: The corresponding value of x1 for the given x0.
        """
        return x0_value + 1

    def compute_gradient(self, func, x):
        """
        Compute the gradient of a function using central differences.

        Parameters:
        func (function): The function to calculate the gradient for.
        x (list or ndarray): The point at which to evaluate the gradient.

        Returns:
        ndarray: The gradient of the function at the given point.
        """
        grad = np.zeros_like(x)
        for i in range(len(x)):
            x_forward = x.copy()
            x_backward = x.copy()
            x_forward[i] += self.step_size
            x_backward[i] -= self.step_size
            grad[i] = (func(x_forward) - func(x_backward)) / (2 * self.step_size)
        return grad

    def gradient_of_objective(self, x):
        """
        Compute the gradient of the objective function using central differences.

        Parameters:
        x (list or ndarray): The point at which to evaluate the gradient of the objective function.

        Returns:
        ndarray: The gradient of the objective function at the given point.
        """
        return self.compute_gradient(self.f, x)

    def gradient_of_constraints(self, x):
        """
        Compute the gradients of the constraint functions using central differences.

        Parameters:
        x (list or ndarray): The point at which to evaluate the gradients of the constraints.

        Returns:
        list: The gradients of each constraint function at the given point.
        """
        return [self.compute_gradient(c, x) for c in self.constraints]

def sgd_without_projection_and_lagrange(
    system_to_optimize, 
    x0, 
    lambda0, 
    step_x=0.01, 
    step_lambda=0.01, 
    max_iter=500, 
    tol=1e-3, 
    batch_size=100,
    seed=None
):
    """
    Stochastic Gradient Descent (SGD) without projection, using the provided class instance methods.
    
    Parameters:
    system_to_optimize (OptimizationWithNoise): Instance of the constrained system to optimize, could have noise.
    x0 (array-like): Initial guess for x.
    lambda0 (array-like): Initial guesses for the Lagrange multipliers, one for each constraint.
    step_x (float): Step size for updating x.
    step_lambda (float): Step size for updating lambda.
    max_iter (int): Maximum number of iterations.
    tol (float): Tolerance for stopping criteria.
    batch_size (int): Size of the minibatches used for SGD.
    seed (int): Random seed for reproducibility.
    
    Returns:
    tuple: (x_opt, solutions, iterations, lambda_opt, lambdas)
        - x_opt: Optimal point x.
        - solutions: List of all x values during optimization.
        - iterations: Total number of iterations performed.
        - lambda_opt: Final values of the Lagrange multipliers.
        - lambdas: List of all lambda values during optimization.
        - h_values: List of all constraint values as evaluated at the optimal point found by the algorithm
    """
    if seed is not None:
        np.random.seed(seed)

    x = np.array(x0, dtype=float)
    lambdas = np.array(lambda0, dtype=float)
    solutions = [x.copy()]
    lambda_history = [lambdas.copy()]

    for iter in range(max_iter):
        # Compute gradients of the objective and constraints as the mean of repeated evaluations
        grad_f_x = np.zeros_like(x, dtype=float)
        grad_h_x = [np.zeros_like(grad, dtype=float) for grad in system_to_optimize.gradient_of_constraints(x)]

        for _ in range(batch_size):
            grad_f_x += system_to_optimize.gradient_of_objective(x)
            current_grad_h_x = system_to_optimize.gradient_of_constraints(x)
            for i in range(len(grad_h_x)):
                grad_h_x[i] += current_grad_h_x[i]

        grad_f_x /= batch_size
        grad_h_x = [grad / batch_size for grad in grad_h_x]


        # Update x using the gradients
        grad_lagrange_term = sum(lmb * grad_h_i for lmb, grad_h_i in zip(lambdas, grad_h_x))
        x = x - step_x * (grad_f_x + grad_lagrange_term)

        # Calculate average of constraint values over the minibatch
        h_values = np.zeros(len(system_to_optimize.constraints), dtype=float)
        for _ in range(batch_size):
            current_h_values = np.array([h_func(x) for h_func in system_to_optimize.constraints])
            h_values += current_h_values
        
        h_values /= batch_size

        # Update Lagrange multipliers using gradient ascent
        lambdas = lambdas + step_lambda * h_values

        # Save progress
        solutions.append(x.copy())
        lambda_history.append(lambdas.copy())

        # Check convergence
        if np.linalg.norm(grad_f_x + grad_lagrange_term) < tol and np.all(np.abs(h_values) < tol):
            break

    return x, solutions, iter + 1, lambdas, lambda_history, h_values

def sgd_with_momentum(
    system_to_optimize, 
    x0, 
    lambda0, 
    step_x=0.01, 
    step_lambda=0.01, 
    max_iter=500, 
    tol=1e-3, 
    batch_size=100, 
    momentum=0.5, 
    seed=None
):
    """
    Stochastic Gradient Descent (SGD) with momentum, using the provided class instance methods.
    
    Parameters:
    system_to_optimize (OptimizationWithNoise): Instance of the constrained system to optimize, could have noise.
    x0 (array-like): Initial guess for x.
    lambda0 (array-like): Initial guesses for the Lagrange multipliers, one for each constraint.
    step_x (float): Step size for updating x.
    step_lambda (float): Step size for updating lambda.
    max_iter (int): Maximum number of iterations.
    tol (float): Tolerance for stopping criteria.
    batch_size (int): Size of the minibatches used for SGD.
    momentum (float): Momentum factor (typically between 0 and 1).
    seed (int): Random seed for reproducibility.
    
    Returns:
    tuple: (x_opt, solutions, iterations, lambda_opt, lambdas)
        - x_opt: Optimal point x.
        - solutions: List of all x values during optimization.
        - iterations: Total number of iterations performed.
        - lambda_opt: Final values of the Lagrange multipliers.
        - lambdas: List of all lambda values during optimization.
        - h_values: List of all constraint values as evaluated at the optimal point found by the algorithm
    """
    if seed is not None:
        np.random.seed(seed)

    x = np.array(x0, dtype=float)
    lambdas = np.array(lambda0, dtype=float)
    solutions = [x.copy()]
    lambda_history = [lambdas.copy()]

    # Initialize momentum terms for x and lambdas
    velocity_x = np.zeros_like(x, dtype=float)
    velocity_lambda = np.zeros_like(lambdas, dtype=float)

    for iter in range(max_iter):
        # Compute gradients of the objective and constraints as the mean of repeated evaluations
        grad_f_x = np.zeros_like(x, dtype=float)
        grad_h_x = [np.zeros_like(grad, dtype=float) for grad in system_to_optimize.gradient_of_constraints(x)]

        for _ in range(batch_size):
            grad_f_x += system_to_optimize.gradient_of_objective(x)
            current_grad_h_x = system_to_optimize.gradient_of_constraints(x)
            for i in range(len(grad_h_x)):
                grad_h_x[i] += current_grad_h_x[i]

        grad_f_x /= batch_size
        grad_h_x = [grad / batch_size for grad in grad_h_x]

        # Update velocity for x using momentum
        grad_lagrange_term = sum(lmb * grad_h_i for lmb, grad_h_i in zip(lambdas, grad_h_x))
        velocity_x = momentum * velocity_x - step_x * (grad_f_x + grad_lagrange_term)

        # Update x using velocity
        x = x + velocity_x

        # Calculate average of constraint values over the minibatch
        h_values = np.zeros(len(system_to_optimize.constraints), dtype=float)
        for _ in range(batch_size):
            current_h_values = np.array([h_func(x) for h_func in system_to_optimize.constraints])
            h_values += current_h_values
        
        h_values /= batch_size

        # Update velocity for lambdas using gradient ascent and momentum
        velocity_lambda = momentum * velocity_lambda + step_lambda * h_values

        # Update lambdas using velocity
        lambdas = lambdas + velocity_lambda

        # Save progress
        solutions.append(x.copy())
        lambda_history.append(lambdas.copy())

        # Check convergence
        if np.linalg.norm(grad_f_x + grad_lagrange_term) < tol and np.all(np.abs(h_values) < tol):
            break

    return x, solutions, iter + 1, lambdas, lambda_history, h_values

def sgd_with_projection_and_lagrange(
    optimizer, x0, lambda0,
    step_x=0.01, step_lambda=0.01, max_iter=500, tol=1e-3
):
    """
    Stochastic Gradient Descent (SGD) with Projection and Lagrange Multipliers

    Parameters:
    optimizer (OptimizationWithNoise): Instance of the OptimizationWithNoise class.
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
        grad_f_x = optimizer.gradient_of_objective(x)
        grad_h_x = optimizer.gradient_of_constraints(x)

        grad = grad_f_x
        for i in range(len(optimizer.constraints)):
            grad += lamb[i] * grad_h_x[i]

        # 2. Update x using the gradient descent step
        x = x - step_x * grad

        # 3. Correct x using the adjustment formulas for each constraint
        for i in range(len(optimizer.constraints)):
            constraint_violation = optimizer.constraints[i](x)  # Evaluate the constraint function
            grad_h_value = grad_h_x[i]           # Gradient of the constraint
            grad_h_norm_squared = np.dot(grad_h_value, grad_h_value)

            # Apply adjustment only if the constraint violation is significant
            if np.abs(constraint_violation) > tol and grad_h_norm_squared > 1e-8:
                adjustment = constraint_violation / grad_h_norm_squared
                x = x - grad_h_value * adjustment

        # 4. Update the Lagrange multipliers using gradient ascent
        for i in range(len(optimizer.constraints)):
            constraint_violation = optimizer.constraints[i](x)
            lamb[i] = lamb[i] + step_lambda * constraint_violation

        # Save the current solution and multiplier
        solutions.append(x.copy())
        lambdas.append(lamb.copy())

        # 5. Check for convergence: norm of the gradient and all constraint values
        constraint_violations = [np.abs(optimizer.constraints[i](x)) for i in range(len(optimizer.constraints))]
        if np.linalg.norm(grad) < tol and max(constraint_violations) < tol:
            break

    # Return the results: optimal x, λ, and optimization history
    return x, solutions, iter, lamb, lambdas

def sgd_with_adam_lagrange(
    system_to_optimize, 
    x0, 
    lambda0, 
    step_x=0.01, 
    step_lambda=0.01, 
    max_iter=500, 
    tol=1e-3, 
    batch_size=100, 
    beta1=0.9, 
    beta2=0.999, 
    epsilon=1e-8, 
    seed=None
):
    """
    Adaptive Moment Estimation (ADAM) optimization algorithm for constrained optimization.
    
    Parameters:
    system_to_optimize (OptimizationWithNoise): Instance of the constrained system to optimize, could have noise.
    x0 (array-like): Initial guess for x.
    lambda0 (array-like): Initial guesses for the Lagrange multipliers, one for each constraint.
    step_x (float): Base step size for updating x.
    step_lambda (float): Base step size for updating lambda.
    max_iter (int): Maximum number of iterations.
    tol (float): Tolerance for stopping criteria.
    batch_size (int): Size of the minibatches used for gradient estimation.
    beta1 (float): Exponential decay rate for the first moment estimates (default: 0.9).
    beta2 (float): Exponential decay rate for the second moment estimates (default: 0.999).
    epsilon (float): A small value to prevent division by zero in ADAM (default: 1e-8).
    seed (int): Random seed for reproducibility.
    
    Returns:
    tuple: (x_opt, solutions, iterations, lambda_opt, lambdas)
        - x_opt: Optimal point x.
        - solutions: List of all x values during optimization.
        - iterations: Total number of iterations performed.
        - lambda_opt: Final values of the Lagrange multipliers.
        - lambdas: List of all lambda values during optimization.
        - h_values: List of all constraint values as evaluated at the optimal point found by the algorithm
    """
    if seed is not None:
        np.random.seed(seed)

    x = np.array(x0, dtype=float)
    lambdas = np.array(lambda0, dtype=float)
    solutions = [x.copy()]
    lambda_history = [lambdas.copy()]

    # Initialize ADAM parameters
    m_x = np.zeros_like(x, dtype=float)  # First moment for x
    v_x = np.zeros_like(x, dtype=float)  # Second moment for x
    m_lambda = np.zeros_like(lambdas, dtype=float)  # First moment for lambdas
    v_lambda = np.zeros_like(lambdas, dtype=float)  # Second moment for lambdas

    for iter in range(1, max_iter + 1):
        # Compute gradients
        grad_f_x = np.zeros_like(x, dtype=float)
        grad_h_x = [np.zeros_like(grad, dtype=float) for grad in system_to_optimize.gradient_of_constraints(x)]

        for _ in range(batch_size):
            grad_f_x += system_to_optimize.gradient_of_objective(x)
            current_grad_h_x = system_to_optimize.gradient_of_constraints(x)
            for i in range(len(grad_h_x)):
                grad_h_x[i] += current_grad_h_x[i]

        grad_f_x /= batch_size
        grad_h_x = [grad / batch_size for grad in grad_h_x]

        grad_lagrange_term = sum(lmb * grad_h_i for lmb, grad_h_i in zip(lambdas, grad_h_x))
        grad_x = grad_f_x + grad_lagrange_term

        # Calculate average of constraint values over the minibatch
        h_values = np.zeros(len(system_to_optimize.constraints), dtype=float)
        for _ in range(batch_size):
            current_h_values = np.array([h_func(x) for h_func in system_to_optimize.constraints])
            h_values += current_h_values
        
        h_values /= batch_size

        grad_lambda = h_values  # Gradient of the constraints (equality constraints assumed)

        # ADAM update for x
        m_x = beta1 * m_x + (1 - beta1) * grad_x
        v_x = beta2 * v_x + (1 - beta2) * (grad_x ** 2)
        m_x_corrected = m_x / (1 - beta1 ** iter)
        v_x_corrected = v_x / (1 - beta2 ** iter)
        x = x - step_x * m_x_corrected / (np.sqrt(v_x_corrected) + epsilon)

        # ADAM update for lambdas
        m_lambda = beta1 * m_lambda + (1 - beta1) * grad_lambda
        v_lambda = beta2 * v_lambda + (1 - beta2) * (grad_lambda ** 2)
        m_lambda_corrected = m_lambda / (1 - beta1 ** iter)
        v_lambda_corrected = v_lambda / (1 - beta2 ** iter)
        lambdas = lambdas + step_lambda * m_lambda_corrected / (np.sqrt(v_lambda_corrected) + epsilon)

        # Save progress
        solutions.append(x.copy())
        lambda_history.append(lambdas.copy())

        # Check convergence
        if np.linalg.norm(grad_x) < tol and np.all(np.abs(h_values) < tol):
            break

    return x, solutions, iter, lambdas, lambda_history, h_values

def augmented_lagrangian_method(
    system_to_optimize, 
    x0, 
    lambda0, 
    step_x=0.01, 
    step_lambda=0.01, 
    max_iter=500, 
    tol=1e-3, 
    batch_size=100, 
    momentum=0.5, 
    rho=1.0,  # Augmented Lagrangian parameter (penalty term)
    seed=None
):
    """
    Augmented Lagrangian Method for constrained optimization using stochastic gradients and momentum.
    
    Parameters:
    system_to_optimize (OptimizationWithNoise): Instance of the constrained system to optimize, could have noise.
    x0 (array-like): Initial guess for x.
    lambda0 (array-like): Initial guesses for the Lagrange multipliers, one for each constraint.
    step_x (float): Step size for updating x.
    step_lambda (float): Step size for updating lambda.
    max_iter (int): Maximum number of iterations.
    tol (float): Tolerance for stopping criteria.
    batch_size (int): Size of the minibatches used for SGD.
    momentum (float): Momentum factor (typically between 0 and 1).
    rho (float): Penalty coefficient in the Augmented Lagrangian method.
    seed (int): Random seed for reproducibility.
    
    Returns:
    tuple: (x_opt, solutions, iterations, lambda_opt, lambdas)
        - x_opt: Optimal point x.
        - solutions: List of all x values during optimization.
        - iterations: Total number of iterations performed.
        - lambda_opt: Final values of the Lagrange multipliers.
        - lambdas: List of all lambda values during optimization.
        - h_values: List of all constraint values as evaluated at the optimal point found by the algorithm
    """
    if seed is not None:
        np.random.seed(seed)

    x = np.array(x0, dtype=float)
    lambdas = np.array(lambda0, dtype=float)
    solutions = [x.copy()]
    lambda_history = [lambdas.copy()]

    # Initialize momentum terms for x and lambdas
    velocity_x = np.zeros_like(x, dtype=float)
    velocity_lambda = np.zeros_like(lambdas, dtype=float)

    for iter in range(max_iter):
        # Initialize gradients
        grad_f_x = np.zeros_like(x, dtype=float)
        grad_h_x = [np.zeros_like(grad, dtype=float) for grad in system_to_optimize.gradient_of_constraints(x)]
        
        # Process the entire minibatch in one loop
        for _ in range(batch_size):
            # Get gradient of the objective function
            grad_f_x += system_to_optimize.gradient_of_objective(x)
            
            # Get gradients for the constraints
            current_grad_h_x = system_to_optimize.gradient_of_constraints(x)
            for i in range(len(grad_h_x)):
                grad_h_x[i] += current_grad_h_x[i]
                
            # Calculate constraint values
            current_h_values = np.array([h_func(x) for h_func in system_to_optimize.constraints])
            if _ == 0:
                h_values = current_h_values
            else:
                h_values += current_h_values

        # Average the gradients over the minibatch
        grad_f_x /= batch_size
        grad_h_x = [grad / batch_size for grad in grad_h_x]
        h_values /= batch_size  # Average the constraint values

        # Augmented Lagrangian update term: penalizing constraint violations
        lagrangian_term = sum(lmb * grad_h_i + 0.5 * rho * grad_h_i**2 for lmb, grad_h_i in zip(lambdas, grad_h_x))

        # Update velocity for x using momentum
        velocity_x = momentum * velocity_x - step_x * (grad_f_x + lagrangian_term)

        # Update x using velocity
        x = x + velocity_x

        # Update velocity for lambdas using gradient ascent and momentum
        velocity_lambda = momentum * velocity_lambda + step_lambda * h_values

        # Update lambdas using velocity
        lambdas = lambdas + velocity_lambda

        # Save progress
        solutions.append(x.copy())
        lambda_history.append(lambdas.copy())

        # Check convergence
        if np.linalg.norm(grad_f_x + lagrangian_term) < tol and np.all(np.abs(h_values) < tol):
            break

    return x, solutions, iter + 1, lambdas, lambda_history, h_values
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

# Dynamic visualization function (showing only the tail of the movement)
def animate_trajectories_multiple_constraints(
    solutions_list, labels, constraint_funcs, objective_func, 
    x_range=(-2, 4), y_range=(-2, 4), levels=20, tail_size=10
):
    """
    Animates the trajectories of optimization algorithms with multiple constraints,
    but only shows the tail (last few points) of each trajectory.
    
    Parameters:
    - solutions_list (list of lists): Solutions for different optimization methods.
    - labels (list of str): Labels for the trajectories.
    - constraint_funcs (list of functions): List of constraint functions to visualize.
    - objective_func (function): Objective function to visualize.
    - x_range (tuple): Range for the x-axis.
    - y_range (tuple): Range for the y-axis.
    - levels (int): Number of contour levels for objective function.
    - tail_size (int): The number of last points to show in the tail of the trajectory.
    """
    # Create a mesh grid for the variables
    x1_vals = np.linspace(*x_range, 400)
    x2_vals = np.linspace(*y_range, 400)
    X1, X2 = np.meshgrid(x1_vals, x2_vals)
    Z = objective_func([X1, X2])

    # Initialize the figure
    fig, ax = plt.subplots(figsize=(10, 8))

    # Plot objective function contours
    ax.contour(X1, X2, Z, levels=levels, cmap="viridis", alpha=0.75)

    # List of constraints and colors
    colors = ['orange', 'red', 'green', 'blue', 'purple']
    
    # Plot constraints as dashed lines
    for i, constraint_func in enumerate(constraint_funcs):
        if callable(constraint_func):
            constraint_vals = constraint_func(x1_vals)
            ax.plot(x1_vals, constraint_vals, color=colors[i % len(colors)], linestyle='--', label=f'Constraint {i+1}')

    # Animation function for each frame
    def animate(i):
        ax.clear()  # Clear the previous plot
        ax.contour(X1, X2, Z, levels=levels, cmap="viridis", alpha=0.75)
        
        # Plot trajectories for solutions, showing only the last "tail_size" points
        for solutions, label in zip(solutions_list, labels):
            start = max(0, i - tail_size)
            tail_solutions = solutions[start:i+1]
            ax.plot([sol[0] for sol in tail_solutions], [sol[1] for sol in tail_solutions], marker='o', label=label)

        # Re-draw the constraints
        for i, constraint_func in enumerate(constraint_funcs):
            if callable(constraint_func):
                constraint_vals = constraint_func(x1_vals)
                ax.plot(x1_vals, constraint_vals, color=colors[i % len(colors)], linestyle='--')

        ax.set_title("Trajectories: Optimization Methods with Multiple Constraints")
        ax.set_xlabel("$x_0$")
        ax.set_ylabel("$x_1$")
        ax.legend()
        ax.grid(True)

    # Create the animation
    ani = FuncAnimation(fig, animate, frames=len(solutions_list[0]), interval=100, repeat=False)
    
    # Save the animation as GIF or MP4
    #ani.save('optimization_trajectories_tail.gif', writer='imagemagick')
    # Or save as MP4
    ani.save('optimization_trajectories_tail.mp4', writer='ffmpeg')

# Run and visualize
if __name__ == "__main__":
    # Create an instance of the OptimizationWithNoise class
    # With a standard deviation of 0, all generated values will be exactly 0.
    spread = 0.00001
    system2opt = OptimizationSystemWithNoise(mean=0, std_dev=spread)


    # Initial guess
    #x0 = [0, 0]
    x0 = np.random.uniform(-2, 3, size=2)
    step = 0.1
    lambda0 = [3, 3]  # Two Lagrange multipliers
    step_lambda = 0.05
    max_iter=200
    batch_size=10

    x_opt_np, solutions_np, iter_np, lamb_np, lambdas_np, h_values_np = sgd_without_projection_and_lagrange(
        system2opt, 
        x0=x0, lambda0=lambda0, 
        step_x=step, step_lambda = step_lambda, max_iter = max_iter, batch_size=batch_size)
    
    x_opt_m, solutions_m, iter_m, lamb_m, lambdas_m, h_values_m = sgd_with_momentum(
        system2opt, 
        x0=x0, lambda0=lambda0, 
        step_x=step, step_lambda = step_lambda, max_iter = max_iter, batch_size=batch_size)

    x_opt_adam, solutions_adam, iter_adam, lamb_adam, lambdas_adam, h_values_adam = sgd_with_adam_lagrange(
        system2opt, 
        x0=x0, lambda0=lambda0, 
        step_x=step, step_lambda = step_lambda, max_iter = max_iter, batch_size=batch_size)

    x_opt_alm, solutions_alm, iter_alm, lamb_alm, lambdas_alm, h_values_alm = augmented_lagrangian_method(
        system2opt, 
        x0=x0, lambda0=lambda0, 
        step_x=step, step_lambda = step_lambda, max_iter = max_iter, batch_size=batch_size)
    
    print(f"Number of iteraction SGD ={iter_np}, SGD momentum={iter_m}, ADAM={iter_adam}, ALM={iter_alm}  ")
    print(f"Solution SGD ={x_opt_np}, SGD momentum ={x_opt_m}, ADAM={x_opt_adam}, ALM={x_opt_alm}")
    print(f"Lagrange multipliers SGD ={h_values_np}, SGD momentum ={h_values_m}, ADAM={h_values_adam}, ALM={h_values_adam}")

    solutions_list = [solutions_np, solutions_m, solutions_adam, solutions_alm]  
    labels = ["SGD (Normal)", "SGD Momentum", "ADAM", "ALM"]

    # Call the function to display the animation
    animate_trajectories_multiple_constraints(
        solutions_list=solutions_list, 
        labels=labels, 
        constraint_funcs=system2opt.inverse_constraints, 
        objective_func=system2opt.evaluate_objective, 
        x_range=(-2, 4), 
        y_range=(-2, 4)
        )
    
    plot_trajectories_multiple_constraints(
        solutions_list, labels,
        system2opt.inverse_constraints,
        objective_func=system2opt.evaluate_objective,
        x_range=(-2, 4), y_range=(-2, 4), levels=20
        )
