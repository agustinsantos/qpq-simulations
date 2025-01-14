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

def bivariate_asymmetric_pdf(x, y):
    """
    Custom density function to create an asymmetric distribution in the range [0, 1].
    """
    density = np.exp(-(x - 0.9)**2 - (y - 0.1)**2)  # Peak shifted
    density += 0.3 * np.exp(-(x - 0.7)**2 - (y - 0.2)**2)  # Second peak with smaller weight
    return density

def metropolis_hastings(n_samples, pdf, bounds=(0, 1)):
    """
    Generates samples from a bivariate distribution using the Metropolis-Hastings algorithm.
    
    :param n_samples: Number of samples to generate.
    :param pdf: Probability density function to sample from.
    :param bounds: Tuple (min, max) indicating the bounds of the distribution.
    :return: A numpy array of shape (n_samples, 2) containing the generated samples.
    """
    current_sample = np.random.rand(2) * (bounds[1] - bounds[0]) + bounds[0]
    samples = []
    
    for _ in range(n_samples):
        proposal = current_sample + np.random.normal(0, 0.05, size=2)
        proposal = np.clip(proposal, bounds[0], bounds[1])
        p_current = pdf(current_sample[0], current_sample[1])
        p_proposal = pdf(proposal[0], proposal[1])
        acceptance_prob = min(1, p_proposal / p_current)
        if np.random.rand() < acceptance_prob:
            current_sample = proposal
        samples.append(current_sample)
    
    return np.array(samples).T


# Run and visualize
if __name__ == "__main__":
    num_players = 2 # dimension
    samples = 5000 # sample size

    # Define target utilities and task counts
    goal_utils = [1/2, 1/2]
    goal_tasks = [1/2, 1/2]

    # Define a seed for the random number generator. This ensures reproducibility of random results.
    seed = 1234567890

    # Create a random number generator using NumPy's default RNG (Random Number Generator)
    rng = np.random.default_rng(seed)

    # Generate samples from the bivariate asymmetric PDF
    player_values = metropolis_hastings(samples, bivariate_asymmetric_pdf)

    # Plot the generated bivariate samples
    # Create a seaborn jointplot with KDE
    g = sns.jointplot(x=player_values[0, :], y=player_values[1, :], kind="kde", color="blue", fill=True)
    g.set_axis_labels('x', 'y', fontsize=16)
    g.plot_joint(sns.kdeplot, color="r", zorder=0, levels=8)
    g.plot_marginals(sns.rugplot, color="r", height=-.15, clip_on=False)
    # Save to file 
    if True:
        plt.savefig("Bivariate_density_example04.png", dpi=300, bbox_inches="tight")
    plt.show()

    plotter = SystemPlotter(x_range=(0, 2), y_range=(-1, 1), levels=30, resolution=50)
    qpqsys = QPQSystem(player_values, goal_utils, goal_tasks)
    plotter.plot(qpqsys.evaluate_objective, 
                 qpqsys.constraints,
                 qpqsys.constraint_labels,
                 show_objective=True, show_constraints=True,
                 solution_point=[1,0],
                 output_file=f"QPQ_contour_example04.png",
                 threshold=0.04)