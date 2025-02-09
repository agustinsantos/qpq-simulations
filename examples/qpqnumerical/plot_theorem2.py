import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve
from mpl_toolkits.mplot3d import Axes3D


# -----------------------------------------------------------------------------------------------------------

# Define parameter ranges
alpha_values = np.linspace(0, 5, 400)
delta1 = 1    # Fixed delta1 for 2D plot
delta2 = 1  # Fixed delta2 for 2D plot

# Compute beta values
beta_pr = (delta1 - alpha_values**2) / (2 * (alpha_values + delta1))
beta_u = (2/3) * (delta2 - alpha_values**2) / (alpha_values + delta2)

# 2D Plot
plt.figure(figsize=(8, 5))
plt.plot(alpha_values, beta_pr, label=r'$\beta_{pr}$', color='b')
plt.plot(alpha_values, beta_u, label=r'$\beta_u$', color='r')
plt.axhline(0, color='black', linestyle='--', linewidth=0.5)
plt.axvline(0, color='black', linestyle='--', linewidth=0.5)
plt.xlabel(r'$\alpha$')
plt.ylabel(r'$\beta$')
plt.title(rf'$\beta$ vs $\alpha$ (Fijando $\delta_1={delta1} y $\delta_2$={delta2})')
plt.legend()
plt.grid()
plt.show()

# -----------------------------------------------------------------------------------------------------------

deviations = np.linspace(-0.6, 0.6, 100)

# Define delta1 deviations around 1
delta1_deviations = deviations
delta1_values = 1 + delta1_deviations  # Compute actual delta1 values
delta2 = 1  # Fixed delta2

beta_solutions = []  # Store beta values where both equations have a solution
alpha_solutions = []  # Store corresponding alpha values

# Define the function whose root we need to find: f(alpha) = beta1 - beta2
def equation_to_solve(alpha, delta1, delta2):
    beta1 = (delta1 - alpha**2) / (2 * (alpha + delta1))
    beta2 = (2/3) * (delta2 - alpha**2) / (alpha + delta2)
    return beta1 - beta2

# Loop over delta1 values and solve for alpha
for delta1 in delta1_values:
    try:
        # Initial guess for alpha (starting near zero)
        alpha_guess = 0.5  
        alpha_solution = fsolve(equation_to_solve, alpha_guess, args=(delta1, delta2))
        
        # Validate the solution
        if np.isfinite(alpha_solution[0]):  # Ensure it's a valid number
            alpha_solutions.append(alpha_solution[0])
            beta_solution = (delta1 - alpha_solution[0]**2) / (2 * (alpha_solution[0] + delta1))
            beta_solutions.append(beta_solution)
        else:
            alpha_solutions.append(np.nan)
            beta_solutions.append(np.nan)
    except:
        alpha_solutions.append(np.nan)
        beta_solutions.append(np.nan)

# Plot results
plt.figure(figsize=(8, 5))
plt.plot(delta1_deviations, beta_solutions, 'o-', color='orange', label=r'$\beta$ solutions')
plt.plot(delta1_deviations, alpha_solutions, 'o-', color='blue', label=r'$\alpha$ solutions')

# Add reference lines
plt.axhline(0, color='black', linestyle='--', linewidth=0.5)
plt.axvline(0, color='black', linestyle='--', linewidth=0.5)

# Labels and title
plt.xlabel(r'Deviation of $\delta_1$ from 1')
plt.ylabel(r'Values of $\beta$ and $\alpha$')
plt.title(r'$\beta$ and $\alpha$ solutions vs $\delta_1$ deviation (fixed $\delta_2=1$)')
plt.legend()
plt.grid()
plt.show()

# -----------------------------------------------------------------------------------------------------------

# Define delta2 deviations around 1 (ranging from -0.2 to +0.2)
delta2_deviations = deviations
delta2_values = 1 + delta2_deviations  # Compute actual delta2 values
delta1 = 1  # Fixed delta1

beta_solutions = []  # Store beta values where both equations have a solution
alpha_solutions = []  # Store corresponding alpha values

# Define the function whose root we need to find: f(alpha) = beta1 - beta2
def equation_to_solve(alpha, delta1, delta2):
    beta1 = (delta1 - alpha**2) / (2 * (alpha + delta1))
    beta2 = (2/3) * (delta2 - alpha**2) / (alpha + delta2)
    return beta1 - beta2

# Loop over delta2 values and solve for alpha
for delta2 in delta2_values:
    try:
        # Initial guess for alpha (starting near zero)
        alpha_guess = 0.5  
        alpha_solution = fsolve(equation_to_solve, alpha_guess, args=(delta1, delta2))
        
        # Validate the solution
        if np.isfinite(alpha_solution[0]):  # Ensure it's a valid number
            alpha_solutions.append(alpha_solution[0])
            beta_solution = (delta1 - alpha_solution[0]**2) / (2 * (alpha_solution[0] + delta1))
            beta_solutions.append(beta_solution)
        else:
            alpha_solutions.append(np.nan)
            beta_solutions.append(np.nan)
    except:
        alpha_solutions.append(np.nan)
        beta_solutions.append(np.nan)

# Plot results
plt.figure(figsize=(8, 5))
plt.plot(delta2_deviations, beta_solutions, 'o-', color='orange', label=r'$\beta$ solutions')
plt.plot(delta2_deviations, alpha_solutions, 'o-', color='blue', label=r'$\alpha$ solutions')

# Add reference lines
plt.axhline(0, color='black', linestyle='--', linewidth=0.5)
plt.axvline(0, color='black', linestyle='--', linewidth=0.5)

# Labels and title
plt.xlabel(r'Deviation of $\delta_2$ from 1')
plt.ylabel(r'Values of $\beta$ and $\alpha$')
plt.title(r'$\beta$ and $\alpha$ solutions vs $\delta_2$ deviation (fixed $\delta_1=1$)')
plt.legend()
plt.grid()
plt.show()

# -----------------------------------------------------------------------------------------------------------

# Define deviations around delta1 = 1 and delta2 = 1
delta1_deviations = deviations
delta2_deviations = deviations

# Create a meshgrid of delta1 and delta2 deviations
delta1_grid, delta2_grid = np.meshgrid(delta1_deviations, delta2_deviations)

# Initialize solution arrays
alpha_solutions = np.full(delta1_grid.shape, np.nan)
beta_solutions = np.full(delta1_grid.shape, np.nan)

# Define the function whose root we need to find: f(alpha) = beta1 - beta2
def equation_to_solve(alpha, delta1, delta2):
    beta1 = (delta1 - alpha**2) / (2 * (alpha + delta1))
    beta2 = (2/3) * (delta2 - alpha**2) / (alpha + delta2)
    return beta1 - beta2

# Solve for each pair of delta1 and delta2 values
for i in range(delta1_grid.shape[0]):
    for j in range(delta1_grid.shape[1]):
        delta1 = 1 + delta1_grid[i, j]  # Convert deviation to actual delta1
        delta2 = 1 + delta2_grid[i, j]  # Convert deviation to actual delta2
        try:
            # Initial guess for alpha (starting near zero)
            alpha_guess = 0.5  
            alpha_solution = fsolve(equation_to_solve, alpha_guess, args=(delta1, delta2))
            
            # Validate the solution
            if np.isfinite(alpha_solution[0]):  # Ensure it's a valid number
                alpha_solutions[i, j] = alpha_solution[0]
                beta_solutions[i, j] = (delta1 - alpha_solution[0]**2) / (2 * (alpha_solution[0] + delta1))
        except:
            pass  # Keep NaN if no solution found

# Create a 3D figure
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

# Plot beta surface (orange)
ax.plot_surface(delta1_grid, delta2_grid, beta_solutions, cmap='Oranges', alpha=0.8, edgecolor='k')

# Plot alpha surface (blue)
ax.plot_surface(delta1_grid, delta2_grid, alpha_solutions, cmap='Blues', alpha=0.8, edgecolor='k')

# Labels and title
ax.set_xlabel(r'Deviation of $\delta_1$ from 1')
ax.set_ylabel(r'Deviation of $\delta_2$ from 1')
ax.set_zlabel(r'Values of $\beta$ and $\alpha$')
ax.set_title(r'$\beta$ (orange) and $\alpha$ (blue) surfaces')

# Show the plot
plt.show()

# -----------------------------------------------------------------------------------------------------------

# 3D Plot
alpha_3d = np.linspace(0, 10, 100)
delta_3d = np.linspace(1, 10, 100)
Alpha, Delta = np.meshgrid(alpha_3d, delta_3d)
Beta1_3D = (Delta - Alpha**2) / (2 * (Alpha + Delta))
Beta2_3D = (2/3) * (Delta - Alpha**2) / (Alpha + Delta)

fig = plt.figure(figsize=(12, 5))

ax1 = fig.add_subplot(121, projection='3d')
ax1.plot_surface(Alpha, Delta, Beta1_3D, cmap='viridis', alpha=0.8)
ax1.set_title(r'$\beta_{pr}$ as function of $\alpha$ and $\delta$')
ax1.set_xlabel(r'$\alpha$')
ax1.set_ylabel(r'$\delta$')
ax1.set_zlabel(r'$\beta$')

ax2 = fig.add_subplot(122, projection='3d')
ax2.plot_surface(Alpha, Delta, Beta2_3D, cmap='plasma', alpha=0.8)
ax2.set_title(r'$\beta_u$ as function of $\alpha$ and $\delta$')
ax2.set_xlabel(r'$\alpha$')
ax2.set_ylabel(r'$\delta$')
ax2.set_zlabel(r'$\beta$')

plt.show()
