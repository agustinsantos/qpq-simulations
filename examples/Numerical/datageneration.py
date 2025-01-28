import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import uniform, beta
from pycop import simulation

# Function to generate independent samples with specified marginal distributions
def generate_independent_samples(n_samples, marginal_distributions = None):
    """
    Generate independent samples given a list of marginal distributions.

    Parameters:
        n_samples (int): Number of samples to generate.
        marginal_distributions (list): List of distributions (from scipy.stats).

    Returns:
        np.ndarray: An array of shape (len(marginal_distributions), n_samples).
    """
    n_players = 2
    # Generate independent samples using the gaussian copula
    corrMatrix = np.array([[1, 0], [0, 1]])
    uniform_samples = simulation.simu_gaussian(n_players, n_samples, corrMatrix)

    if marginal_distributions != None:
        # Transform uniform samples to beta marginals
        samples_marginal_1 = marginal_distributions[0].ppf(uniform_samples[0])
        samples_marginal_2 = marginal_distributions[1].ppf(uniform_samples[1])

        # Combine samples into bivariate data
        samples = np.vstack([samples_marginal_1, samples_marginal_2])
    else:
        samples = uniform_samples
    return samples

# Function to generate samples using a copula
def generate_gaussian_copula_samples(n_samples, rho = 0.0):
    """
    Generate samples using a copula with specified parameters and marginals.

    Parameters:
        n_samples (int): Number of samples to generate.
        copula_type (str): Type of copula ('clayton', 'gumbel', etc.).
        rho (float): Copula parameter.
    Returns:
        np.ndarray: An array of shape (len(marginal_distributions), n_samples).
    """
    # Create a correlation matrix that defines the correlation structure between two variables.
    # The diagonal elements are set to 1 (each variable is perfectly correlated with itself),
    # and the off-diagonal elements are set to rho1, indicating the correlation between the two variables.
    corrMatrix = np.array([[1, rho], [rho, 1]])

    n_players = 2
    # Generate  samples using the gaussian copula
    samples = simulation.simu_gaussian(n_players, n_samples, corrMatrix)

    return samples


# Function to generate samples using a copula
def generate_copula_samples(n_samples, copula_type, theta, asymmetric=False):
    """
    Generate samples using a copula with specified parameters and marginals.

    Parameters:
        n_samples (int): Number of samples to generate.
        copula_type (str): Type of copula ('clayton', 'gumbel', etc.).
        theta (float): Copula parameter (e.g., dependence strength).
    Returns:
        np.ndarray: An array of shape (len(marginal_distributions), n_samples).
    """
    n_players = 2
    # Generate uniform samples using the copula
    u1, u2 = simulation.simu_archimedean(copula_type, n_players, n_samples, theta)
    if asymmetric:
        u1, u2 = 1 - u1, u2
    samples = np.array([u1, u2])

    return samples

# Function to plot bivariate samples
def plot_samples(samples, title, x_label='x', y_label='y'):
    """
    Plot bivariate samples with kernel density estimation.

    Parameters:
        samples (np.ndarray): Bivariate data to plot.
        title (str): Plot title.
        x_label (str): Label for the x-axis.
        y_label (str): Label for the y-axis.
    """
    g = sns.jointplot(x=samples[0, :], y=samples[1, :], kind="kde", color="blue", fill=True)
    g.set_axis_labels(x_label, y_label, fontsize=12)
    plt.suptitle(title, y=1.02)

    output_file = "./images/" + title + ".png"
    plt.savefig(output_file, dpi=600, bbox_inches="tight")
    print(f"Plot saved to {output_file}")

    plt.show()