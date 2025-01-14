import numpy as np

#!pip install pycop --quiet
from pycop import simulation
from pycop import mixture
from pycop import simulation
from pycop import utils

import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde
from scipy.stats import uniform



from plot_system import SystemPlotter
from QPQSystem import QPQSystem

# Function to generate bivariate samples using copulas
def generate_bivariate(n_players, n_samples, theta=1.5):
    combination = [
        {"type": "clayton", "weight": 1/3, "theta": 2},
        {"type": "gumbel", "weight": 1/3, "theta": 3}
    ]

    samples = np.array(simulation.simu_mixture(n_players, n_samples, combination))

    return samples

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

    player_values = generate_bivariate(num_players, samples)

    # Plot the generated bivariate samples
    # Create a seaborn jointplot with KDE
    g = sns.jointplot(x=player_values[0, :], y=player_values[1, :], kind="kde", color="blue", fill=True)
    g.set_axis_labels('x', 'y', fontsize=16)
    #g.plot_joint(sns.kdeplot, color="r", zorder=0, levels=8)
    #g.plot_marginals(sns.rugplot, color="r", height=-.15, clip_on=False)
    plt.show()

    plotter = SystemPlotter(x_range=(0, 2), y_range=(-1, 1), levels=30, resolution=50)
    qpqsys = QPQSystem(player_values, goal_utils, goal_tasks)
    plotter.plot(qpqsys.evaluate_objective, 
                 qpqsys.constraints,
                 qpqsys.constraint_labels,
                 show_objective=True, show_constraints=True,
                 solution_point=[1,0],
                 output_file=f"QPQ_contour_copula01.png",
                 threshold=0.03)