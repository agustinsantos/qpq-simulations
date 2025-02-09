import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import itertools
from scipy.stats import uniform, beta, gaussian_kde
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

from bivariate_distribution import Bidistribution
from qpq_optimization_system import QPQOptimizationSystem
from datageneration import generate_independent_samples

# Function to generate and plot the joint distribution
def plot_joint_distribution(sample_x, sample_y, save_as=None):
    """
    Plot the joint distribution of x and y samples with KDE and save the plot if a filename is provided.
    
    :param sample_x: The x samples
    :param sample_y: The y samples
    :param save_as: Filename to save the plot, if provided
    """
    sns.set_theme(style="whitegrid")
    joint_plot = sns.JointGrid(x=sample_x, y=sample_y, marginal_ticks=True)
    joint_plot.plot_joint(sns.kdeplot, cmap="viridis", levels=20, fill=False, linewidths=2)
    joint_plot.plot_marginals(sns.kdeplot, fill=True, color="skyblue", alpha=0.5)

    # Add titles and labels
    joint_plot.set_axis_labels("X (Beta Distribution)", "Y (Beta Distribution)")
    plt.suptitle("Bivariate KDE with Marginal Distributions", y=1.02)

    if save_as:
        plt.savefig(save_as)
    else:
        plt.show()

# Function to generate samples for plotting
def generate_samples_for_plot(bidistribution, n_samples):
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
    Z = np.array([[bidistribution.pi(x, y) for x in x_grid] for y in y_grid])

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

# Main function to run the scenarios
if __name__ == "__main__":
    debug = True
    save_dir = "./"

    # Clayton copula parameter (positive for positive dependence)
    # If theta = 0 we obtain the independence copula.
    theta = 0
    if (theta == 0):
        copula = 'independent'
        copula_name = f"{copula}"
    else:
        copula = 'clayton'
        copula_name = f"{copula}-{theta}"

    # Parameters for the beta distributions (alpha and beta)
    num_cluster1 = 1
    num_cluster2 = 1
    alpha_x, beta_x = 1, num_cluster1  # Parameters for x
    alpha_y, beta_y = 1, num_cluster2  # Parameters for y

    result_file_path = save_dir + f"lambda_optimization_results-{copula_name}-{num_cluster1}-{num_cluster2}.csv"

    # Create an instance of the bivariate distribution
    # Scenario: Independent with marginals
    #marginals = [uniform(loc=0, scale=1), uniform(loc=0, scale=1)]
    marginals = [beta(alpha_x, beta_x), beta(alpha_y,beta_y)]
    bidistribution = Bidistribution(alpha_x, beta_x, alpha_y, beta_y, copula_type=copula, theta=theta)

    # Generate random samples for x and y
    n_samples = 10000

    # Generate samples for plotting
    sample_x, sample_y = generate_samples_for_plot(bidistribution, n_samples)

    # Call the function to plot the joint distribution and optionally save the plot
    plot_joint_distribution(sample_x, sample_y, save_as=None)#"joint_distribution_plot.png")

    # Set the range and step size for deviations
    utility_deviation_range = np.arange(-0.2, 0.2, 0.005)
    if 0.0 not in utility_deviation_range:
        utility_deviation_range = np.sort(np.append(utility_deviation_range, 0.0))
    
    tasks_deviation_range = np.arange(-0.2, 0.2, 0.005)
    if 0.0 not in tasks_deviation_range:
        tasks_deviation_range = np.sort(np.append(tasks_deviation_range, 0.0))

    # Generate all possible (utility_deviation, tasks_deviation) pairs
    all_scenarios = list(itertools.product(utility_deviation_range, tasks_deviation_range))

    # Sort pairs by their distance to (0,0)
    all_scenarios = sorted(all_scenarios, key=lambda x: abs(x[0]) + abs(x[1]))

    # Define expected columns
    expected_columns = [
        "num_cluster1", "num_cluster2", "utility_deviation", "tasks_deviation",
        "lambda1", "lambda2", "objective", "effort1", "effort2", 
        "tasks1", "tasks2", "constraint1", "constraint2"
    ]
    
    # Load existing results if file exists
    if os.path.exists(result_file_path):
        existing_results = pd.read_csv(result_file_path)
        
        # Ensure the loaded data contains expected columns
        if not set(expected_columns).issubset(existing_results.columns):
            raise ValueError("El archivo CSV existente no tiene las columnas esperadas.")
        
        completed_scenarios = set(zip(existing_results["utility_deviation"], existing_results["tasks_deviation"]))
    else:
        existing_results = pd.DataFrame(columns=expected_columns)
        completed_scenarios = set()

    # Parameters
    save_every = 50  # Save every 50 iterations
    results = []

    # Output data storage
    results = []

    # Iterate through scenarios in the sorted order
    for utility_deviation, tasks_deviation in all_scenarios:
        if (utility_deviation, tasks_deviation) in completed_scenarios:
            continue  # Skip already processed scenarios

        goal_utils = (beta_y + 1) / (beta_x + 1) + utility_deviation
        goal_tasks = (beta_y) / (beta_x + beta_y) + tasks_deviation
        print(f"Trying with goal_utils={goal_utils:.2f}, goal_tasks={goal_tasks:.2f}")

        output_file = f"./images/{copula_name}_B({alpha_x},{beta_x})-B({alpha_y},{beta_y})_U{goal_utils:.4f}_T{goal_tasks:.4f}.png"

        # Initial guesses for lambda1, lambda2
        initial_guess = [0.80, 0.20]  # [lambda1, lambda2]

        # Create the optimization system with Min model and specific constraints
        qpq_system = QPQOptimizationSystem(
            model_type="min",
            effort_constraint="percentage_of_others",
            task_constraint="percentage_of_total",
            bidistribution=bidistribution,
            goal_utils = goal_utils,
            goal_tasks = goal_tasks
        )
        # Solve for the lambda1 that minimizes the system equation
        solution = qpq_system.optimize(initial_guess)

        # Check the result
        if solution.success:
            lambda1_optimal, lambda2_optimal = solution.x
            results.append({
                    "num_cluster1": num_cluster1,
                    "num_cluster2": num_cluster2,
                    "utility_deviation": utility_deviation,
                    "tasks_deviation": tasks_deviation,
                    "lambda1": lambda1_optimal,
                    "lambda2": lambda2_optimal,
                    "objective": qpq_system.model.total_effort([lambda1_optimal, lambda2_optimal]),
                    "effort1": qpq_system.model.effort_player1(lambda1_optimal, lambda2_optimal),
                    "effort2": qpq_system.model.effort_player2(lambda1_optimal, lambda2_optimal),
                    "tasks1": qpq_system.model.tasks_player1(lambda1_optimal, lambda2_optimal),
                    "tasks2": 1 - qpq_system.model.tasks_player2(lambda1_optimal, lambda2_optimal),
                    "constraint_effort": qpq_system.effort_constraint_func([lambda1_optimal, lambda2_optimal]),
                    "constraint_tasks": qpq_system.task_constraint_func([lambda1_optimal, lambda2_optimal])
                })
            # Save results periodically
            if len(results) >= save_every:
                results_df = pd.DataFrame(results)
                
                # Ensure the correct column order
                results_df = results_df.reindex(columns=expected_columns)

                results_df.to_csv(result_file_path, mode="a", header=not os.path.exists(result_file_path), index=False)
                results = []  # Clear buffer

            if (debug):
                print(f"Optimal lambda1: {lambda1_optimal}, Optimal lambda2: {lambda2_optimal}")
                # Evaluate objective and constraints at the solution
                obj_value = qpq_system.model.total_effort([lambda1_optimal, lambda2_optimal])
                constraint_effort_value = qpq_system.effort_constraint_func([lambda1_optimal, lambda2_optimal])
                constraint_tasks_value = qpq_system.task_constraint_func([lambda1_optimal, lambda2_optimal])
                print(f"\tOptimal lambda1: {lambda1_optimal}, Optimal lambda2: {lambda2_optimal}")
                print(f"\tObjective value: {obj_value:.8f}")
                print(f"\tConstraint utility: {constraint_effort_value:.8f}")
                print(f"\tConstraint tasks: {constraint_tasks_value:.8f}")

                val_effort1 = qpq_system.model.effort_player1(lambda1_optimal, lambda2_optimal)
                val_effort2 = qpq_system.model.effort_player2(lambda1_optimal, lambda2_optimal)
                print(f"Effort 1: {val_effort1:.8f}, Effort 2: {val_effort2:.8f}")
                print(f"Effort 1/Effort 2: {val_effort1/val_effort2:.8f}, Effort 2/Effort 1: {val_effort2/val_effort1:.8f}")
                print(f"%Effort 1: {val_effort1/obj_value:.8f}, %Effort 2: {val_effort2/obj_value:.8f}")
                print(f"Tasks 1: {qpq_system.model.tasks_player1(lambda1_optimal, lambda2_optimal):.8f}, Tasks 2: {qpq_system.model.tasks_player2(lambda1_optimal, lambda2_optimal):.8f}")           
        else:
            print("Failed to find a solution.")

    # Save any remaining results
    if results:
        results_df = pd.DataFrame(results)
        results_df = results_df.reindex(columns=expected_columns)
        results_df.to_csv(result_file_path, mode="a", header=not os.path.exists(result_file_path), index=False)

    # Train a regression model to predict lambdas
    X = results_df[["utility_deviation", "tasks_deviation"]]
    y_lambda1 = results_df["lambda1"]
    y_lambda2 = results_df["lambda2"]

    # Polynomial regression for lambda1
    model_lambda1 = make_pipeline(PolynomialFeatures(degree=2), LinearRegression())
    model_lambda1.fit(X, y_lambda1)

    # Polynomial regression for lambda2
    model_lambda2 = make_pipeline(PolynomialFeatures(degree=2), LinearRegression())
    model_lambda2.fit(X, y_lambda2)

    # Display regression coefficients
    print("Lambda1 model coefficients:")
    print(model_lambda1.named_steps["linearregression"].coef_)
    print("\nLambda2 model coefficients:")
    print(model_lambda2.named_steps["linearregression"].coef_)

    # Plot results and predictions
    sns.scatterplot(x="utility_deviation", y="lambda1", data=results_df, label="Lambda1")
    sns.scatterplot(x="utility_deviation", y="lambda2", data=results_df, label="Lambda2", color="orange")
    title = f"Lambda Values vs Utility Deviation ({copula_name}, {num_cluster1},{num_cluster2})"
    plt.title(title)
    plt.legend()
    file = "./images/" + title+".png"
    plt.savefig(file, dpi=600, bbox_inches="tight")
    print(f"Plot saved to {file}")
    plt.show()