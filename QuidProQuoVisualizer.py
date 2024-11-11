import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import random_correlation
import seaborn as sns

from QuidProQuo import QuidProQuo

class QuidProQuoVisualizer:
    def __init__(self, qpq_instance):
        """
        Initializes the QuidProQuoVisualizer class with an instance of QuidProQuo.

        Parameters:
        - qpq_instance (QuidProQuo): An instance of the QuidProQuo class.
        """
        self.qpq = qpq_instance

    def plot_joint_distribution(self):
        """Plots the joint distribution of the utilities."""
        # Get utilities from the QuidProQuo instance
        u = self.qpq.player_values
        #print(u)

        # Create joint plot
        h = sns.jointplot(x=u[0], y=u[1], kind="hex")
        _ = h.set_axis_labels("U1", "U2", fontsize=16)
        _ = h.fig.suptitle('Joint distribution for U1, U2')

        # Calculate normalized lambdas for the first player
        normalized_lambdas = self.qpq.normalize_lambdas(player_index=0)
        slope = normalized_lambdas[1, 0]  # λ_1,0
        intercept = normalized_lambdas[1, 1]  # λ_1,1

        # Create line based on normalized lambdas
        x_values = np.array([0, 1])
        y_values = slope * x_values + intercept

        # Plot the transformation line
        _ = h.ax_joint.plot(x_values, y_values, 'r-', linewidth=1)

    def plot_transformed_values(self):
        """Plots the transformed values and the transformation line."""
        u = self.qpq._apply_transform()
        #print(u)

        # Create joint plot
        h = sns.jointplot(x=u[0], y=u[1], kind="hex")
        _ = h.set_axis_labels("U1", "U2", fontsize=16)
        _ = h.fig.suptitle('Joint distribution for U1, U2')

        # Calculate normalized lambdas for the first player
        normalized_lambdas = self.qpq.normalize_lambdas(player_index=0)
        slope = normalized_lambdas[1, 0]  # λ_1,0
        intercept = normalized_lambdas[1, 1]  # λ_1,1

        # Create line based on normalized lambdas
        x_values = np.array([0, 1])
        y_values = slope * x_values + intercept

        # Plot the transformation line
        _ = h.ax_joint.plot(x_values, y_values, 'r-', linewidth=1)