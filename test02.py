import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import random_correlation
import seaborn as sns

from QuidProQuo import QuidProQuo
from QuidProQuoVisualizer import QuidProQuoVisualizer
from QuidProQuoBatch import QuidProQuoBatch

# Generate random player values and lambdas for demonstration
num_players = 2  # Number of players
num_samples = 200  # Number of samples (rounds)
# np.random.seed(42)  # Uncomment this for reproducibility
batch_size = 50  # Batch size, should be an exact divisor of the sample size

# Generating random player values between 0 and 1
player_values = np.random.rand(num_players, num_samples)

# Setting lambdas for diagonal lines (y = x) for each player
lambdas = np.array([[1, 0],  # Player 1: y = 1 * x + 0
                    [1, 0]]) # Player 2: y = 1 * x + 0

# Create an instance of QuidProQuoBatch
qpq_instance = QuidProQuoBatch(player_values, lambdas, batch_size, False)

# Get the total number of batches
print(f"Total batches: {qpq_instance.total_batches()}")

# Iterate over all batches
for batch_indices in qpq_instance:
    # batch_indices contains the indices of the current batch
    print(f"Batch indices: {batch_indices}")

    # You can call methods for each batch, for example:
    system_utility = qpq_instance.get_system_utility()
    print(f"System Utility for the current batch: {system_utility}")

    # Access other batch-specific values
    print(f"Assigned Tasks (batch): {qpq_instance.get_task_distribution()}")
    print(f"Utilities (batch): {qpq_instance.get_utilities()}")