import numpy as np
import matplotlib.pyplot as plt

# Define the custom bivariate density function
def bivariate_asymmetric_pdf(x, y):
    """
    Custom density function to create an asymmetric distribution in the range [0, 1].
    """
    density = np.exp(-(x - 0.8)**2 - (y - 0.2)**2)  # Peak shifted to (0.8, 0.2)
    density += 0.3 * np.exp(-(x - 0.2)**2 - (y - 0.8)**2)  # Second peak with smaller weight
    return density

# Generate (n=2, m) samples from the asymmetric bivariate distribution
def generate_samples(n, m):
    samples = []
    for _ in range(m):
        # Generate random (x, y) values from a uniform distribution between [0, 1]
        x, y = np.random.uniform(0, 1, 2)
        
        # Evaluate the density at (x, y)
        density = bivariate_asymmetric_pdf(x, y)
        
        # Store the sample with the corresponding density
        samples.append([x, y, density])
    
    return np.array(samples)

# bivariate_distribution function using generate_samples to generate data
def bivariate_distribution(m):
    """
    Generates m samples of bivariate data using an asymmetric distribution.
    
    Args:
        m: Number of samples to generate
        
    Returns:
        samples: A numpy array of shape (m, 3) containing (x, y, density) for each sample.
    """
    n = 2  # Bivariate data, so always 2 dimensions
    return generate_samples(n, m)

# Function to calculate the empirical CDF
def empirical_cdf(x, data):
    # Sort the data
    sorted_data = np.sort(data)
    # Get the rank (position of the value in the sorted data)
    rank = np.searchsorted(sorted_data, x, side='right')
    # Estimate the empirical CDF as the rank over the total number of data points
    return rank / len(data)

# Transform samples to have uniform marginals using empirical CDF
def transform_to_uniform_marginals_empirical(x, y):
    u = np.array([empirical_cdf(val, x) for val in x])
    v = np.array([empirical_cdf(val, y) for val in y])
    return u, v

# Number of samples to generate
n_samples = 1000

# Generate bivariate samples from the asymmetric distribution
samples = bivariate_distribution(n_samples)

# Extract x and y values from the samples
x = samples[:, 0]
y = samples[:, 1]

# Transform the samples to have uniform marginals using the empirical CDFs
u, v = transform_to_uniform_marginals_empirical(x, y)

# Plot the original samples and the transformed samples with uniform marginals
plt.figure(figsize=(8, 6))

# Plot the original samples
plt.subplot(1, 2, 1)
plt.scatter(x, y, color='blue', alpha=0.5, s=10)
plt.title('Original Samples')
plt.xlabel('x')
plt.ylabel('y')

# Plot the transformed samples with uniform marginals
plt.subplot(1, 2, 2)
plt.scatter(u, v, color='green', alpha=0.5, s=10)
plt.title('Samples with Uniform Marginals')
plt.xlabel('u')
plt.ylabel('v')

plt.tight_layout()
plt.show()
