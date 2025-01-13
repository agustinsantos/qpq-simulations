import numpy as np
import matplotlib.pyplot as plt

# Simulate an empirical function with stochastic behavior
def empirical_function(x, y, n_samples=100):
    """
    Generates values based on an empirical distribution.
    The output is a sample generated from a base function with added random noise.
    """
    base_value = np.sin(x) + np.cos(y)  # Base deterministic function
    noise = np.random.normal(scale=0.5, size=n_samples)  # Random noise
    samples = base_value + noise
    return samples

# Define a constraint function
def constraint_function(x, y):
    """
    A sample constraint: distance to the ideal solution (x^2 + y^2 <= 4).
    Returns 0 for feasible points, and a positive value for infeasible points.
    """
    return max(0, x**2 + y**2 - 4)  # Inside a circle of radius 2

# Define the range for the parameters
x = np.linspace(-5, 5, 200)  # Range of x values
y = np.linspace(-5, 5, 200)  # Range of y values
X, Y = np.meshgrid(x, y)  # Create a 2D grid for x and y values

# Initialize arrays for the function values and constraint status
Z = np.zeros_like(X)  # To store function values
constraint_mask = np.zeros_like(X, dtype=bool)  # To store feasible points

# Evaluate the function and the constraints
for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        # Generate samples at the current grid point
        samples = empirical_function(X[i, j], Y[i, j], n_samples=100)
        # Use the mean as the representative value
        Z[i, j] = np.mean(samples)
        # Check if the point satisfies the constraint
        constraint_mask[i, j] = constraint_function(X[i, j], Y[i, j]) == 0

# Apply the mask to exclude infeasible points
Z_masked = np.ma.masked_where(~constraint_mask, Z)

# Plot the contour
plt.figure(figsize=(10, 8))

# Contour plot for the empirical function
contour = plt.contour(X, Y, Z, levels=20, cmap='viridis', alpha=0.5)
plt.clabel(contour, inline=True, fontsize=10)

# Contour plot for the masked (feasible) area
contour_filled = plt.contourf(X, Y, Z_masked, levels=20, cmap='coolwarm', alpha=0.8)

# Add a colorbar to represent the function values
plt.colorbar(contour_filled, label="Mean value (Feasible Area)")

# Highlight the feasible region boundary (constraint)
constraint_boundary = plt.contour(
    X, Y, constraint_mask.astype(int),
    levels=[0.5],
    colors="red",
    linestyles="--",
    linewidths=2,
    label="Constraint boundary"
)

# Add title and axis labels
plt.title("Contour Plot with Constraints")
plt.xlabel("x")
plt.ylabel("y")
plt.legend(["Constraint Boundary"])
# Display the plot
plt.show()
