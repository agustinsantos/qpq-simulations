import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import random_correlation
import seaborn as sns

#!pip install pycop --quiet

from pycop import simulation
from pycop import utils

from QuidProQuo import QuidProQuo
from QuidProQuoVisualizer import QuidProQuoVisualizer
from QuidProQuoBatch import QuidProQuoBatch
from QuidProQuoEstimator import QuidProQuoEstimator

num_players = 2 # dimension
arr_samples = [1000, 2500, 5000, 7500, 10000, 15000, 20000] #[1000, 2500, 5000, 7500, 10000, 15000, 20000, 25000, 30000, 35000, 40000, 50000]

# Define a seed for the random number generator. This ensures reproducibility of random results.
seed = 1234567890

# Create a random number generator using NumPy's default RNG (Random Number Generator)
rng = np.random.default_rng(seed)

# Set the correlation coefficient between two variables (rho1).
# A value of  0.0 indicates independence.
# A value of -0.5 indicates a moderate negative correlation.
rho1 = 0.0 #-0.5

# Create a correlation matrix that defines the correlation structure between two variables.
# The diagonal elements are set to 1 (each variable is perfectly correlated with itself),
# and the off-diagonal elements are set to rho1, indicating the correlation between the two variables.
corrMatrix = np.array([[1, rho1], [rho1, 1]])

# Display the correlation matrix
print(f"corrMatrix={corrMatrix}")

# define the total iterations
n_iter = 500

# Initialize lambda values
initial_lambdas = np.array([[1, 0], [1, 0]])

# Define target utilities and task counts
goal_utils = [1/2, 1/2]
goal_tasks = [1/2, 1/2]

# Set the order of the norm for penalization
q = 2.0
history_utilities = np.zeros((n_iter, len(arr_samples)))
history_utility_penalty = np.zeros((n_iter, len(arr_samples)))
history_task_penalty = np.zeros((n_iter, len(arr_samples)))

for idx, samples in enumerate(arr_samples):
    print(f"Working with samples={samples}")
    for iter in range(n_iter):
        player_values = simulation.simu_gaussian(num_players, samples, corrMatrix)
        qpq_instance = QuidProQuo(player_values, initial_lambdas, "max", False)

        original_utility = qpq_instance.get_system_utility()  # Current utility with current lambdas
        original_utilities = qpq_instance.get_utilities()
        original_assigned_tasks = qpq_instance.get_task_distribution()

        mean_utility_per_player = original_utilities/original_utilities.sum()
        utility_penalty = np.power((mean_utility_per_player - goal_utils)/goal_utils, q)
        task_count_penalty = np.power((original_assigned_tasks - goal_tasks)/goal_tasks, q)

        history_utilities[iter, idx] = original_utility.sum()
        history_utility_penalty[iter, idx] = utility_penalty.sum()
        history_task_penalty[iter, idx] = task_count_penalty.sum()

history_utilities_df = pd.DataFrame(history_utilities)
history_utility_penalty_df = pd.DataFrame(history_utility_penalty)
history_task_penalty_df = pd.DataFrame(history_task_penalty)

history_utilities_df.to_csv('history_utilities.csv', index=True)
history_utilities_df.columns = arr_samples
history_utility_penalty_df.to_csv('history_utility_penalty.csv', index=True)
history_utility_penalty_df.columns = arr_samples
history_task_penalty_df.to_csv('history_task_penalty.csv', index=True)
history_task_penalty_df.columns = arr_samples

print(history_utilities_df)

# Initialise the subplot function using number of rows and columns
fig, axis = plt.subplots(3, 1)
flattened_axes = fig.axes

sns.boxplot(width=0.2, data=history_utilities_df, ax=flattened_axes[0], showfliers=False).set_title("history_utilities")
sns.boxplot(width=0.2, data=history_utility_penalty_df, ax=flattened_axes[1], showfliers=False).set_title("history_utility_penalty")
sns.boxplot(width=0.2, data=history_task_penalty_df, ax=flattened_axes[2], showfliers=False).set_title("history_task_penalty")

# Display the plot
plt.show()
fig.savefig('qpq_history_argmax.png')