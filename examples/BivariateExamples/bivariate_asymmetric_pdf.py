import numpy as np
import matplotlib.pyplot as plt

# Define a custom bivariate density function
def bivariate_asymmetric_pdf(x, y):
    """
    Custom density function to create an asymmetric distribution in the range [0, 1].
    """
    # Asymmetric components with respect to the diagonal x=y
    density = np.exp(-(x - 0.8)**2 - (y - 0.2)**2)  # Peak shifted to (0.8, 0.2)
    density += 0.5 * np.exp(-(x - 0.3)**2 - (y - 0.7)**2)  # Second peak with smaller weight
    return density

# Generate a grid of values
x = np.linspace(0, 1, 100)
y = np.linspace(0, 1, 100)
X, Y = np.meshgrid(x, y)

# Compute the density at each point
Z = bivariate_asymmetric_pdf(X, Y)

# Normalize the distribution (to make it a valid probability distribution)
Z /= np.sum(Z)

# Visualize the distribution using a color map
plt.figure(figsize=(8, 6))
plt.contourf(X, Y, Z, levels=50, cmap="viridis")
plt.colorbar(label="Probability Density")
plt.title("Asymmetric Bivariate Distribution")
plt.xlabel("x")
plt.ylabel("y")
plt.show()
