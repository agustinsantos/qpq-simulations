import numpy as np
import matplotlib.pyplot as plt
#!pip install pycop --quiet
from pycop import simulation

from plot_system import SystemPlotter
from QPQSystem import QPQSystem
from Optimization import sgd_normal, sgd_with_momentum, sgd_with_adam, augmented_lagrangian_method




# Run and visualize
if __name__ == "__main__":
    num_players = 2 # dimension
    samples = 2000 # sample size
    # Define target utilities and task counts
    goal_utils = [1/2, 1/2]
    goal_tasks = [1/2, 1/2]

    # Define a seed for the random number generator. This ensures reproducibility of random results.
    seed = 1234567890

    # Create a random number generator using NumPy's default RNG (Random Number Generator)
    rng = np.random.default_rng(seed)

    # Set the correlation coefficient between two variables (rho1).
    # A value of  0.0 indicates independence.
    # A value of -0.5 indicates a moderate negative correlation.
    rho1 = 0.0 #-0.5

    # Create a correlation matrix that defines the correlation structure between two variables.
    # The diagonal elements are set to 1 (each variable is perfectly correlated with itself),
    # and the off-diagonal elements are set to rho1, indicating the correlation between the two variables.
    corrMatrix = np.array([[1, rho1], [rho1, 1]])

    # Display the correlation matrix
    print(f"corrMatrix={corrMatrix}")

    player_values = simulation.simu_gaussian(num_players, samples, corrMatrix)

    plotter = SystemPlotter(x_range=(0, 2), y_range=(-1, 1), levels=30, resolution=50)
    qpqsys = QPQSystem(player_values, goal_utils, goal_tasks)

    # Initial guess
    #x0 = [0, 0]
    x0 = [np.random.uniform(0.7, 1.3), np.random.uniform(-0.3, 0.3)]
    step = 0.1
    lambda0 = [3, 3]  # Two Lagrange multipliers
    step_lambda = 0.05
    max_iter=500
    batch_size=10

    x_opt_np, solutions_np, iter_np, lamb_np, lambdas_np, h_values_np = sgd_normal(
        qpqsys, 
        x0=x0, lambda0=lambda0, 
        step_x=step, step_lambda = step_lambda, max_iter = max_iter, batch_size=batch_size)
    
    x_opt_m, solutions_m, iter_m, lamb_m, lambdas_m, h_values_m = sgd_with_momentum(
        qpqsys, 
        x0=x0, lambda0=lambda0, 
        step_x=step, step_lambda = step_lambda, max_iter = max_iter, batch_size=batch_size)

    x_opt_adam, solutions_adam, iter_adam, lamb_adam, lambdas_adam, h_values_adam = sgd_with_adam(
        qpqsys, 
        x0=x0, lambda0=lambda0, 
        step_x=step, step_lambda = step_lambda, max_iter = max_iter, batch_size=batch_size)

    x_opt_alm, solutions_alm, iter_alm, lamb_alm, lambdas_alm, h_values_alm = augmented_lagrangian_method(
        qpqsys, 
        x0=x0, lambda0=lambda0, 
        step_x=step, step_lambda = step_lambda, max_iter = max_iter, batch_size=batch_size)
    
    print(f"Number of iteraction SGD ={iter_np}, SGD momentum={iter_m}, ADAM={iter_adam}, ALM={iter_alm}  ")
    print(f"Solution SGD ={x_opt_np}, SGD momentum ={x_opt_m}, ADAM={x_opt_adam}, ALM={x_opt_alm}")
    print(f"Lagrange multipliers SGD ={h_values_np}, SGD momentum ={h_values_m}, ADAM={h_values_adam}, ALM={h_values_adam}")

    solutions_list = [solutions_np, solutions_m, solutions_adam, solutions_alm]  
    labels = ["SGD (Normal)", "SGD Momentum", "ADAM", "ALM"]

    # Call the function to display the animation
    plotter = SystemPlotter(x_range=(0, 2), y_range=(-1, 1), levels=12, resolution=20)
    plotter.plot_trajectories_multiple_constraints(
        solutions_list, labels,
        objective_func=qpqsys.evaluate_objective,
        constraint_funcs=qpqsys.constraints
        )
