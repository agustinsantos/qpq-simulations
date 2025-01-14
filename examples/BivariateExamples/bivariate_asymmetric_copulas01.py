import numpy as np
import matplotlib.pyplot as plt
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
    n = 3
    m = 2000

    combination = [
        #{"type": "clayton", "weight": 1/3, "theta": 2},
        {"type": "gumbel", "weight": 1/3, "theta": 3}
    ]

    samples = np.array(simulation.simu_mixture(2, n_samples, combination)).T

    return samples

# Number of samples to generate
n_samples = 5000

# Generate bivariate samples
samples = generate_bivariate_with_uniform_marginals(n_samples)

# Plot the generated bivariate samples
plt.figure(figsize=(8, 6))
plt.scatter(samples[:, 0], samples[:, 1], alpha=0.5, color='blue', s=10)
plt.title("Bivariate Sample with Uniform Marginals (Clayton Copula - pycop)")
plt.xlabel("x")
plt.ylabel("y")
plt.show()

# Marginals
x_marginal = samples[:, 0]
y_marginal = samples[:, 1]

# Plot the marginals to verify they are uniform
plt.figure(figsize=(8, 6))
plt.subplot(1, 2, 1)
plt.hist(x_marginal, bins=30, density=True, color='red', alpha=0.6)
plt.title("Marginal Distribution of X")
plt.subplot(1, 2, 2)
plt.hist(y_marginal, bins=30, density=True, color='green', alpha=0.6)
plt.title("Marginal Distribution of Y")
plt.show()
