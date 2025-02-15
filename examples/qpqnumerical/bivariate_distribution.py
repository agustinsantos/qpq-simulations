from scipy.stats import beta
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

class Bidistribution:
    """Class to compute some bivariate distributions (based on copulas)."""
    
    def __init__(self, alpha_x=1, beta_x=1, alpha_y=1, beta_y=1, copula_type='independent', theta=0.0):
        """
        Initialize the Bidistribution with given parameters.
        
        :param copula_type: Type of copula ('clayton', 'independent', etc.)
        :param theta: Copula parameter (used in Clayton copula)
        :param alpha_x, beta_x: Parameters of Beta distribution for X
        :param alpha_y, beta_y: Parameters of Beta distribution for Y
        """
        self.copula_type = copula_type.lower()
        if self.copula_type == 'independent':
            self.theta = 0.0
        else:
            self.theta = theta
        self.alpha_x = alpha_x
        self.beta_x = beta_x
        self.alpha_y = alpha_y
        self.beta_y = beta_y
    
    def clayton_copula_density(self, u, v):
        """ Clayton copula density function """
        theta = self.theta
        if theta == 0:
            return 1  # Reduces to independence
        factor = (theta + 1) * (u * v) ** (-theta - 1)
        denominator = (u ** -theta + v ** -theta - 1) ** (-2 - 1/theta)
        return factor * denominator
    
    def copula_density(self, u, v):
        """ Select and compute the appropriate copula density. """
        if self.copula_type == 'clayton':
            return self.clayton_copula_density(u, v)
        elif self.copula_type == 'independent':
            return 1  # Independence copula
        else:
            raise ValueError(f"Unsupported copula type: {self.copula_type}")
    
    def joint_density(self, x, y):
        """ Joint density using the selected copula and Beta marginals """
        if not (0 < x < 1 and 0 < y < 1):
            return 0
        
        # Marginal Beta densities
        f_x = beta.pdf(x, self.alpha_x, self.beta_x)
        f_y = beta.pdf(y, self.alpha_y, self.beta_y)
        
        # Transform x, y to uniform [0,1]
        u, v = beta.cdf(x, self.alpha_x, self.beta_x), beta.cdf(y, self.alpha_y, self.beta_y)
        
        # Compute copula density
        c_theta = self.copula_density(u, v)
        return f_x * f_y * c_theta
    
    @staticmethod
    def beta_pdf_simplified(x, a, b):
        """Computes the Beta(a, b) density at point x using simplified formulas when possible."""
        if x < 0 or x > 1:
            return 0  # The Beta distribution is only defined for 0 <= x <= 1

        # Special cases where a or b is 1
        if a == 1 and b == 1:
            return 1.0  # Uniform distribution U(0,1)
        #elif a == 1:
        #    return (1 - x) ** (b - 1)
        #elif b == 1:
        #    return x ** (a - 1)
        
        # General case using the Beta function
        return beta.pdf(x, a, b)             

    def pi(self, x, y):
        """ Compute the probability density at (x, y). """
        if self.copula_type == 'independent':
            # Evaluate the probability density at (x, y) using beta marginals
            density_x = Bidistribution.beta_pdf_simplified(x, self.alpha_x, self.beta_x)
            density_y = Bidistribution.beta_pdf_simplified(y, self.alpha_y, self.beta_y)
            return density_x * density_y
        else:
            return self.joint_density(x, y)
 
    # Function to generate and plot the joint distribution
    def plot_joint_distribution(self, n_samples, save_as=None):
        """
        Plot the joint distribution of x and y samples with KDE and save the plot if a filename is provided.
        
        :param sample_x: The x samples
        :param sample_y: The y samples
        :param save_as: Filename to save the plot, if provided
        """
        # Generate samples for plotting
        sample_x, sample_y = self.generate_samples_for_plot(n_samples)
        sns.set_theme(style="whitegrid")
        joint_plot = sns.JointGrid(x=sample_x, y=sample_y, marginal_ticks=True)
        joint_plot.plot_joint(sns.kdeplot, cmap="viridis", levels=20, fill=False, linewidths=2)
        joint_plot.plot_marginals(sns.kdeplot, fill=True, color="skyblue", alpha=0.5)

        # Add titles and labels
        joint_plot.set_axis_labels("X distribution", "Y distribution")
        plt.suptitle("Bivariate density with marginal distributions", y=1.02)

        if save_as:
            plt.savefig(save_as)
        else:
            plt.show()

    # Function to generate samples
    def generate_samples_for_plot(self, n_samples):
        """
        Generate samples for plotting from a bivariate distribution.

        :param bidistribution: the bivariate distribution
        :param n_samples: Number of samples to generate
        :return: Tuple of (sample_x, sample_y)
        """

        # Visualize the density on a grid
        x_grid = np.linspace(0, 1, 100)  # Define grid range for x
        y_grid = np.linspace(0, 1, 100)  # Define grid range for y
        X, Y = np.meshgrid(x_grid, y_grid)
        Z = np.array([[self.pi(x, y) for x in x_grid] for y in y_grid])

        # Flatten the grid into lists of points (X_flat, Y_flat, Z_flat)
        X_flat = X.ravel()
        Y_flat = Y.ravel()
        Z_flat = Z.ravel()

        # Normalize Z so that it represents a probability distribution
        Z_flat /= Z_flat.sum()

        # Sample points (X, Y) according to the density Z
        indices = np.random.choice(len(X_flat), size=n_samples, p=Z_flat)
        sample_x = X_flat[indices]
        sample_y = Y_flat[indices]

        return sample_x, sample_y