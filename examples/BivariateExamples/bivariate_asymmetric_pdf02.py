import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

def bivariate_asymmetric_pdf(x, y):
    """
    Custom density function to create an asymmetric distribution in the range [0, 1].
    """
    density = np.exp(-(x - 0.8)**2 - (y - 0.2)**2)  # Peak shifted to (0.8, 0.2)
    density += 0.3 * np.exp(-(x - 0.2)**2 - (y - 0.8)**2)  # Second peak with smaller weight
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
    
    return np.array(samples)

# Generate 10000 samples from the bivariate asymmetric PDF
n_samples = 10000
samples = metropolis_hastings(n_samples, bivariate_asymmetric_pdf)

# Create a seaborn jointplot with KDE
g = sns.jointplot(x=samples[:, 0], y=samples[:, 1], kind="kde", color="blue", fill=True)
#g.plot_joint(sns.kdeplot, color="r", zorder=0, levels=8)
#g.plot_marginals(sns.rugplot, color="r", height=-.15, clip_on=False)
plt.show()
