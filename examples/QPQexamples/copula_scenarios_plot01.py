import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import uniform, beta
from pycop import simulation
from plot_system import SystemPlotter
from QPQSystem import QPQSystem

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
def generate_copula_samples(n_samples, copula_type, theta):
    """
    Generate samples using a copula with specified parameters and marginals.

    Parameters:
        n_samples (int): Number of samples to generate.
        copula_type (str): Type of copula ('clayton', 'gumbel', etc.).
        theta (float): Copula parameter (e.g., dependence strength).
    Returns:
        np.ndarray: An array of shape (len(marginal_distributions), n_samples).
    """
    combination = [
        {"type": copula_type, "weight": 1, "theta": theta}
    ]
    n_players = 2
    # Generate uniform samples using the copula
    samples = np.array(simulation.simu_mixture(n_players, n_samples, combination))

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

# Function to evaluate and plot QPQSystem
def evaluate_qpq_system(samples, goal_utils, goal_tasks, file_name):
    """
    Evaluate and plot the QPQSystem using the given samples and parameters.

    Parameters:
        samples (np.ndarray): Bivariate data for the QPQ system.
        goal_utils (list): Target utilities for each player.
        goal_tasks (list): Target tasks for each player.
        file_name (str): Name of the output file to save the plot.
    """
    plotter = SystemPlotter(x_range=(0, 2), y_range=(-1, 1), levels=30, resolution=50)
    qpqsys = QPQSystem(samples, goal_utils, goal_tasks)
    plotter.plotv2(
        qpqsys.evaluate_objective,
        qpqsys.constraints,
        qpqsys.constraint_labels,
        show_objective=True,
        show_constraints=True,
        solution_point=[1, 0],
        output_file=file_name,
        threshold=0.03
    )

# Main function to run the scenarios
if __name__ == "__main__":
    num_samples = 3000
    goal_utils = [0.5, 0.5]
    goal_tasks = [0.5, 0.5]

    # # Scenario 1: Independent with uniform marginals
    uniform_marginals = [uniform(loc=0, scale=1), uniform(loc=0, scale=1)]
    samples = generate_independent_samples(num_samples)
    plot_samples(samples, "Independent Samples with Uniform Marginals")
    evaluate_qpq_system(samples, goal_utils, goal_tasks, "./images/QPQ_uniform_marginals.png")

    # # Scenario 2: Independent with beta marginals
    beta_scenarios = [
        ([beta(a=1, b=1), beta(a=1, b=2)], "Beta(1,1) and Beta(1,2)", [1/3, 2/3], [1/3, 2/3]),
        ([beta(a=1, b=1), beta(a=1, b=3)], "Beta(1,1) and Beta(1,3)", [1/4, 3/4], [1/4, 3/4]),
        ([beta(a=1, b=3), beta(a=1, b=5)], "Beta(1,3) and Beta(1,5)", [3/8, 5/8], [3/8, 5/8])
    ]
    for marginals, label, gutils, gtasks in beta_scenarios:
        samples = generate_independent_samples(num_samples, marginals)
        plot_samples(samples, f"Independent Samples with Marginals: {label}")
        evaluate_qpq_system(samples, gutils, gtasks, f"./images/QPQ_beta_{label.replace(' ', '_').replace(',', '')}.png")

    # Scenario 3: Correlated with copula (independent copula with various degrees of correlation)
    for rho in [0.3, 0.8, 0.95, -0.3, -0.8, -0.95]:
        samples = generate_gaussian_copula_samples(num_samples, rho=rho)
        plot_samples(samples, f"Correlated Samples (Gaussian Copula, Rho={rho})")
        evaluate_qpq_system(samples, goal_utils, goal_tasks, f"./images/QPQ_gaussian_copula_rho_{rho}.png")

    # Scenario 4: Correlated with Archimedean copulas (e.g., Clayton copula)
    for theta in [2, 5, 10]:
        samples = generate_copula_samples(num_samples, copula_type="clayton", theta=theta)
        plot_samples(samples, f"Correlated Samples (Clayton Copula, Theta={theta})")
        evaluate_qpq_system(samples, goal_utils, goal_tasks, f"./images/QPQ_clayton_copula_theta_{theta}.png")

    # Scenario 5: Correlated with Archimedean copulas (e.g., gumbel copula)
    for theta in [2, 5, 10]:
        samples = generate_copula_samples(num_samples, copula_type="gumbel", theta=theta)
        plot_samples(samples, f"Correlated Samples (Gumbel Copula, Theta={theta})")
        evaluate_qpq_system(samples, goal_utils, goal_tasks, f"./images/QPQ_gumbel_copula_theta_{theta}.png")

    # Scenario 6: Independent with beta marginals
    beta_scenarios = [
        ([beta(a=1, b=2), beta(a=1, b=2)], "Beta(1,2) and Beta(1,2) 2-2", [2/4, 2/4], [2/4, 2/4]),
        ([beta(a=1, b=2), beta(a=1, b=2)], "Beta(1,2) and Beta(1,2) 1-3", [1/4, 3/4], [1/4, 3/4]),
        ([beta(a=1, b=2), beta(a=1, b=2)], "Beta(1,2) and Beta(1,2) 1-9", [1/10, 9/10], [1/10, 9/10])
    ]
    for marginals, label, gutils, gtasks in beta_scenarios:
        samples = generate_independent_samples(num_samples, marginals)
        plot_samples(samples, f"Independent Samples with Marginals: {label}")
        evaluate_qpq_system(samples, gutils, gtasks, f"./images/QPQ_beta_{label.replace(' ', '_').replace(',', '.')}.png")