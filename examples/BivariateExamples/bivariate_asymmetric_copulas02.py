import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde
from scipy.stats import uniform
from pycop import mixture
from pycop import simulation
from pycop import utils

# Function to generate bivariate samples using a Clayton copula with uniform marginals
def generate_bivariate_with_uniform_marginals(n_samples, theta=1.5):
    # Generate uniform marginals between [0, 1] for the copula
    u = uniform.rvs(size=n_samples)
    v = uniform.rvs(size=n_samples)
    
    # Create an instance of the copula with a Clayton copula type
    n = 2

    combination = [
        {"type": "clayton", "weight": 1/3, "theta": 2},
        {"type": "gumbel", "weight": 1/3, "theta": 3}
    ]

    samples = np.array(simulation.simu_mixture(n, n_samples, combination)).T

    return samples

# Number of samples to generate
n_samples = 5000

# Generate bivariate samples
samples = generate_bivariate_with_uniform_marginals(n_samples)

# Plot the generated bivariate samples
# Create a seaborn jointplot with KDE
g = sns.jointplot(x=samples[:, 0], y=samples[:, 1], kind="kde", color="blue", fill=True)
g.set_axis_labels('x', 'y', fontsize=16)
#g.plot_joint(sns.kdeplot, color="r", zorder=0, levels=8)
#g.plot_marginals(sns.rugplot, color="r", height=-.15, clip_on=False)
plt.show()
