import numpy as np
import hashlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.animation as animation
from QPQSystem import QPQSystem


def sgd_normal(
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

def sgd_with_adam(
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