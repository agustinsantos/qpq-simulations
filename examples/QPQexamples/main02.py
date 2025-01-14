import numpy as np

#!pip install pycop --quiet
from pycop import simulation
from pycop import utils


from plot_system import SystemPlotter
from QPQSystem import QPQSystem

# Run and visualize
if __name__ == "__main__":
    num_players = 2 # dimension
    samples = 3000 # sample size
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
    plotter.plot(qpqsys.evaluate_objective, 
                 qpqsys.constraints,
                 qpqsys.constraint_labels,
                 show_objective=True, show_constraints=True,
                 solution_point=[1,0],
                 output_file=f"QPQ_contour_rho_{rho1}.png",
                 threshold=0.03)