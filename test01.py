import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import random_correlation
import seaborn as sns

from QuidProQuo import QuidProQuo
from QuidProQuoVisualizer import QuidProQuoVisualizer

# Generate random player values and lambdas for demonstration
num_players = 2  # Number of players
num_samples = 200  # Number of samples (rounds)
# np.random.seed(42)  # Uncomment this for reproducibility

# Generating random player values between 0 and 1
player_values = np.random.rand(num_players, num_samples)

# Setting lambdas for diagonal lines (y = x) for each player
lambdas = np.array([[1, 0],  # Player 1: y = 1 * x + 0
                    [0.5, 0.4]]) # Player 2: y = 1 * x + 0

# Create an instance of QuidProQuo
qpq_instance = QuidProQuo(player_values, lambdas)

# Calculate system utility
system_utility = qpq_instance.get_system_utility()

# Get task distribution and utilities
task_distribution = qpq_instance.get_task_distribution()
utilities = qpq_instance.get_utilities()
normalized_lambdas = qpq_instance.normalize_lambdas()

print(system_utility, task_distribution, utilities,normalized_lambdas)

# Create an instance of the visualizer
visualizer = QuidProQuoVisualizer(qpq_instance)

# Plot the joint distribution
visualizer.plot_joint_distribution()

# Plot the transformed values
visualizer.plot_transformed_values()