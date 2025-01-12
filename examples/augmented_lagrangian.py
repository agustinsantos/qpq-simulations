import numpy as np
import matplotlib.pyplot as plt

def augmented_lagrangian(f, grad_f, h, grad_h, x0, mu=10, beta=1.5, tol=1e-5, max_iter=1000):
    """
    Solve a constrained optimization problem using the Augmented Lagrangian method.
    """
    x = np.array(x0, dtype=float)
    lambd = 0.0  # Initial Lagrange multiplier
    k = 0
    solutions = [x.copy()]  # To track the solution path

    while k < max_iter:
        # Define the augmented Lagrangian
        def lagrangian(x):
            return f(x) + lambd * h(x) + (mu / 2) * h(x)**2

        def grad_lagrangian(x):
            return grad_f(x) + lambd * grad_h(x) + mu * h(x) * grad_h(x)

        # Solve the unconstrained optimization problem (gradient descent step)
        grad = grad_lagrangian(x)
        step = 1e-2  # Fixed step size
        for _ in range(100):  # Inner loop to approximate optimal x for current λ and μ
            grad = grad_lagrangian(x)
            x = x - step * grad

        # Save the solution for visualization
        solutions.append(x.copy())

        # Update the Lagrange multiplier and penalty parameter
        lambd += mu * h(x)
        mu *= beta

        # Check convergence
        if abs(h(x)) < tol and np.linalg.norm(grad) < tol:
            break
        k += 1

    return x, lambd, solutions

def sgd_with_constraints(f, grad_f, h, grad_h, x0, step=0.01, tol=1e-5, max_iter=1000):
    """
    Solve a constrained optimization problem using SGD with projection onto the constraint.
    """
    x = np.array(x0, dtype=float)
    solutions = [x.copy()]  # To track the solution path

    for k in range(max_iter):
        # Gradient descent step
        grad = grad_f(x)
        x = x - step * grad

        # Project onto the constraint surface: x1 + x2 = 1
        x -= grad_h(x) * (h(x) / np.dot(grad_h(x), grad_h(x)))

        # Save the solution for visualization
        solutions.append(x.copy())

        # Check convergence
        if np.linalg.norm(grad) < tol and abs(h(x)) < tol:
            break

    return x, solutions

# Define the problem functions
def f(x):
    return x[0]**2 + x[1]**2

def grad_f(x):
    return np.array([2 * x[0], 2 * x[1]])

def h(x):
    return x[0] + x[1] - 1

def grad_h(x):
    return np.array([1, 1])

# Initial guess
x0 = [2, 2]

# Solve the problem using ALM
x_opt_alm, lambda_opt, solutions_alm = augmented_lagrangian(f, grad_f, h, grad_h, x0)

# Solve the problem using SGD with projection
x_opt_sgd, solutions_sgd = sgd_with_constraints(f, grad_f, h, grad_h, x0)

# Visualization
x1_vals = np.linspace(-1, 3, 400)
x2_vals = np.linspace(-1, 3, 400)
X1, X2 = np.meshgrid(x1_vals, x2_vals)
Z = X1**2 + X2**2

plt.figure(figsize=(10, 8))
plt.contour(X1, X2, Z, levels=20, cmap="viridis", alpha=0.75)

# Plot the ALM solution path
plt.plot([sol[0] for sol in solutions_alm], [sol[1] for sol in solutions_alm], marker='o', color='red', label='ALM Path')
plt.scatter(solutions_alm[-1][0], solutions_alm[-1][1], color='blue', label='ALM Solution', zorder=5)

# Plot the SGD solution path
plt.plot([sol[0] for sol in solutions_sgd], [sol[1] for sol in solutions_sgd], marker='x', color='green', label='SGD Path')
plt.scatter(solutions_sgd[-1][0], solutions_sgd[-1][1], color='purple', label='SGD Solution', zorder=5)

# Constraint line
plt.axline((0, 1), slope=-1, color='orange', linestyle='--', label='Constraint: x1 + x2 = 1')

plt.title("Solution Paths: ALM vs SGD with Projection")
plt.xlabel("$x_1$")
plt.ylabel("$x_2$")
plt.legend()
plt.grid(True)
plt.show()
