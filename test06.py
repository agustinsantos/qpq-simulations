import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import random_correlation
from sklearn.model_selection import GridSearchCV
import seaborn as sns
import json

#!pip install pycop --quiet

from pycop import simulation
from pycop import utils

from QuidProQuo import QuidProQuo
from QuidProQuoVisualizer import QuidProQuoVisualizer
from QuidProQuoBatch import QuidProQuoBatch
from QuidProQuoSKLEstimator import QuidProQuoSKLEstimator

num_players = 2 # dimension
samples = 300000 # sample size
# Define the batch size
batch_size = 10000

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

# Define target utilities and task counts
goal_utils = [1/2, 1/2]
goal_tasks = [1/2, 1/2]

# Initialize lambda values
initial_lambdas = np.array([[1, 0], [0.5, 0.5]])
# Initialize random lambda values
# initial_lambdas = np.random.rand(num_players, 2)

# Define the search space for each parameter
param_grid = {
    'w_array': [np.array([1.0, 1.0]), np.array([5.0, 5.0]), np.array([10, 10])],  # Different weights for penalties
    'q': [2.0, 3.0, 4.0],  # Different L^q norm orders for penalization
    'learning_rate': [0.001, 0.01, 0.1],  # Different learning rates
    'max_iters': [500, 1000, 2000],  # Different numbers of iterations
    'tolerance': [1e-3, 1e-4, 1e-5],  # Different tolerance levels
}

# Create an instance of `QuidProQuoSKLEstimator` with utility and task goals
estimator = QuidProQuoSKLEstimator(
    initial_lambdas=initial_lambdas,
    batch_size=batch_size,
    goal_utils=goal_utils,
    goal_tasks=goal_tasks,
    optimizer='SGD'
)

# Use GridSearchCV to find the best combination of parameters
grid_search = GridSearchCV(
    estimator=estimator,
    param_grid=param_grid,
    scoring='neg_mean_squared_error',  # Evaluation metric (example)
    cv=3,  # Number of folds for cross-validation
    verbose=1,
    n_jobs=-1  # Use all available cores
)

# Fit the model
grid_search.fit(player_values.T)

# Save best parameters and score to a JSON file
best_params = grid_search.best_params_
best_score = grid_search.best_score_

best_results = {
    'best_params': best_params,
    'best_score': best_score
}

with open("best_results.json", "w") as f:
    json.dump(best_results, f, indent=4)

# Save the full search history (all parameter combinations and scores) to a CSV file
results_df = pd.DataFrame(grid_search.cv_results_)
results_df.to_csv("grid_search_results.csv", index=False)

# Display best results
print("Best parameters found:")
print(best_params)

print("Best score (negative MSE):")
print(best_score)

# Access the best model
best_model = grid_search.best_estimator_

# Estimated lambdas with the best parameters
estimated_lambdas = best_model.get_estimated_lambdas()

print("Estimated lambdas:")
print(estimated_lambdas)
