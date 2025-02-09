from scipy.stats import beta
import numpy as np

class Bidistribution:
    """Class to compute some bivariate distributions (based on copulas)."""
    
    def __init__(self, alpha_x=1, beta_x=2, alpha_y=1, beta_y=2, copula_type='clayton', theta=1.0):
        """
        Initialize the Bidistribution with given parameters.
        
        :param copula_type: Type of copula ('clayton', 'independent', etc.)
        :param theta: Copula parameter (used in Clayton copula)
        :param alpha_x, beta_x: Parameters of Beta distribution for X
        :param alpha_y, beta_y: Parameters of Beta distribution for Y
        """
        self.copula_type = copula_type.lower()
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
    
    def pi(self, x, y):
        """ Compute the probability density at (x, y). """
        if (x >= 0 and x <= 1) and (y >= 0 and y <= 1):
            return (self.beta_x)*x**(self.beta_x - 1) * (self.beta_y)*y**(self.beta_y - 1) # kde.evaluate([x, y])  # Evaluate the probability density at (x, y)
        else:
            return 0
        #return self.joint_density(x, y)