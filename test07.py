import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import random_correlation
from sklearn.model_selection import GridSearchCV
import seaborn as sns

#!pip install pycop --quiet

from pycop import simulation
from pycop import utils

from QuidProQuo import QuidProQuo
from QuidProQuoVisualizer import QuidProQuoVisualizer
from QuidProQuoBatch import QuidProQuoBatch
from QuidProQuoSKLEstimator import QuidProQuoSKLEstimator

num_players = 2 # dimension
samples = 300000 # sample size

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

player_values = simulation.simu_gaussian(num_players, samples, corrMatrix)

# Set weight factors for penalties
w_array = np.array([20, 20])

# Set the order of the norm for penalization
q = 2.0

# define the total iterations
n_iter = 150

# Initialize lambda values
initial_lambdas = np.array([[1, 0], [0.5, 0.5]])
# Initialize random lambda values
# initial_lambdas = np.random.rand(num_players, 2)

# steps size
learning_rate = 0.01
decay_rate = 0.05

# tolerance
tolerance_error=1e-5

# Define the batch size
batch_size = 30000

# Define target utilities and task counts
goal_utils = [1/2, 1/2]
goal_tasks = [1/2, 1/2]

# Initialize the estimator
estimator = QuidProQuoSKLEstimator(
    initial_lambdas=initial_lambdas,
    batch_size=batch_size,
    w_array=w_array,
    q=q,
    goal_utils=goal_utils,
    goal_tasks=goal_tasks,
    learning_rate=learning_rate,
    decay_rate=decay_rate,
    tolerance=tolerance_error,
    max_iters=n_iter,
    optimizer='ALM'  # You can change to 'SGD', 'Adam' or 'ALM' if preferred
)

# Run the estimation process
estimator.fit(player_values)
estimated_lambdas = estimator.get_estimated_lambdas()

# Display the results
print("Estimated Lambda Values:")
print(estimated_lambdas)

#print("Score history:")
#print(estimator.history_score)

#print("Estimated Normalized Lambda Values:")
#print(estimator.get_estimated_normilazed_lambdas())

# TODO: https://scipython.com/blog/visualizing-the-gradient-descent-method/