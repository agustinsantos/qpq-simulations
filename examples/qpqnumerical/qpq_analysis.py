import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
import seaborn as sns
import itertools
from scipy.optimize import curve_fit
import re

# Define the Generalized Quotient function
def quotient_generalized(x, a, b, c):
    return a / (x + b) + c

# Define the rational function (quotient of two quadratic polynomials)
def rational_quadratic(x, a, b, c, d, e, f):
    denominator = d * x**2 + e * x + f
    # Avoid division by zero by adding a small epsilon to the denominator
    return (a * x**2 + b * x + c) / (denominator + 1e-8)

# Define the new rational function
def rational_modified(x, a, b, c, d):
    denominator = (x - d) ** 2
    return (a * x**2 + b * x + c) / (denominator + 1e-8)  # Avoid division by zero

# Function to estimate initial parameters dynamically
def estimate_initial_p0(x, y):
    num_coeffs = np.polyfit(x, y, 2)  # Quadratic fit for numerator
    d_guess = 0.1 #np.median(x)  # Estimate d as the median of x
    p0 = [*num_coeffs, d_guess]  # [a, b, c, d]
    return p0

# Compute initial guesses dynamically
def estimate_initial_params(x, y):
    a_init = max(y)  # Approximate max value
    b_init = min(x)  # Smallest x value as a shift
    c_init = 0.33 #min(y)  # Approximate min value (asymptote)
    return [a_init, b_init, c_init]

# Function to estimate p0 dynamically
def estimate_initial_p0v2(x, y):
    # Fit a quadratic polynomial to the data for numerator and denominator
    num_coeffs = np.polyfit(x, y, 2)  # Quadratic fit (returns [a, b, c])
    denom_coeffs = np.polyfit(x, np.ones_like(y), 2)  # Approximate denominator as flat

    # Combine coefficients into p0
    p0 = [*num_coeffs, *num_coeffs] #*denom_coeffs]  # [a, b, c, d, e, f]
    return p0

# Directory where the CSV files are located
save_dir = './optimization_results2/'
ROUND_DECIMALS = 5
EXPLORATION_MARGIN = 0.03

# Define expected columns
expected_columns = [
    'model','copula_name', 'effort_constraint','task_constraint',
    "num_cluster1", "num_cluster2", "optimal_goal_utility", "optimal_goal_tasks", 
    "actual_goal_utility", "actual_goal_tasks", "utility_deviation", "tasks_deviation",
    "lambda1", "lambda2", "objective", "effort1", "effort2", 
    "tasks1", "tasks2", "constraint1", "constraint2"
]

# Get the list of CSV files in the directory
csv_files = [f for f in os.listdir(save_dir) if f.endswith('.csv') and f.startswith('optimization_results')]

# Iterate over each CSV file and plot the graph
for csv_file in csv_files:
    result_file_path = os.path.join(save_dir, csv_file)
    # Load existing results if file exists
    print(f"Loading existing results from {result_file_path}")
    results_df = pd.read_csv(result_file_path)
    
    # Ensure the loaded data contains expected columns
    if not set(expected_columns).issubset(results_df.columns):
        raise ValueError(f"CSV file {result_file_path} does not have the expected columns.")
    
    # Open the corresponding failed file
    failed_file_path = result_file_path.replace('optimization_results_', 'optimization_failed_')
    print(failed_file_path)
    if os.path.exists(failed_file_path):
        print(f"Loading failed results from {failed_file_path}")
        failed_df = pd.read_csv(failed_file_path)
    else:
        failed_df = pd.DataFrame(columns=results_df.columns)
        
    # Extract values from the filename
    pattern = r'optimization_results_(\w+)_(\w+)_effort_percentage_of_(\w+)_tasks_percentage_of_(\w+)_(\d+)_(\d+)\.csv'
    match = re.match(pattern, csv_file)

    if not match:
        raise ValueError(f"Filename {csv_file} does not match the expected pattern.")

    copula_name, model, effort_part, task_part, num_cluster1, num_cluster2 = match.groups()
    effort_constraint = f"effort_percentage_of_{effort_part}"
    task_constraint = f"tasks_percentage_of_{task_part}"
    model_name = f"{copula_name}_{model}_{effort_constraint}_{task_constraint}_{num_cluster1}_{num_cluster2}"

    # Analyze the change of lambdas when one deviation is fixed
    fixed_deviation = 0.0

    # Filter data for fixed utility_deviation
    lambda_vs_tasks = results_df[np.isclose(results_df["utility_deviation"], fixed_deviation, atol=1e-3)]
    lambda_vs_tasks = lambda_vs_tasks.sort_values(by="tasks_deviation")

    # Filter data for fixed tasks_deviation
    lambda_vs_utility = results_df[np.isclose(results_df["tasks_deviation"], fixed_deviation, atol=1e-3)]
    lambda_vs_utility = lambda_vs_utility.sort_values(by="utility_deviation")
    
    X_tasks = lambda_vs_tasks[["tasks_deviation"]].values.astype(float).flatten()
    y_lambda1_tasks = lambda_vs_tasks["lambda1"].values.astype(float).flatten()
    y_lambda2_tasks = lambda_vs_tasks["lambda2"].values.astype(float).flatten()


    # Plot for tasks deviation fixed
    plt.figure(figsize=(10, 6))
    plt.plot(X_tasks, y_lambda1_tasks, 'o', label="Slope (observed)", color="blue")
    plt.plot(X_tasks, y_lambda2_tasks, 'o', label="Intersect (observed)", color="orange")
    #title = f"Slope vs Intersect with fixed utility deviation = 0.0 ({copula_name}, {num_cluster1}, {num_cluster2})"
    title = (f"Slope vs Intersect util dev. = 0.0 "
         f"({copula_name}, {num_cluster1}, {num_cluster2}, "
         f"Model: {model}, Effort Constraint: {effort_part}, "
         f"Task Constraint: {task_part})")
    plt.title(title)
    plt.xlabel("Tasks Deviation")
    plt.ylabel("Lambda Values")
    plt.legend()
    model_analysis_file = os.path.join(save_dir, f"tasks_analysis_{model_name}.png")
    if (not os.path.exists(model_analysis_file)):
        plt.savefig(model_analysis_file, dpi=600, bbox_inches="tight")
        print(f"Plot saved to {model_analysis_file}")
    plt.show()


    X_utility = lambda_vs_utility[["utility_deviation"]].values
    y_lambda1_utility = lambda_vs_utility["lambda1"].values
    y_lambda2_utility = lambda_vs_utility["lambda2"].values

    # Plot for utility deviation fixed
    plt.figure(figsize=(10, 6))
    plt.plot(X_utility, y_lambda1_utility, 'o', label="Slope (observed)", color="blue")
    plt.plot(X_utility, y_lambda2_utility, 'o', label="Intersect (observed)", color="orange")
    #title = f"Slope vs Intersect with fixed tasks deviation = 0.0 ({copula_name}, {num_cluster1}, {num_cluster2})"
    # Get the shorter version of effort_constraint
    title = (f"Slope vs Intersect Tasks dev. = 0.0 "
         f"({copula_name}, {num_cluster1}, {num_cluster2}, "
         f"Model: {model}, Effort Constraint: {effort_part}, "
         f"Task Constraint: {task_part})")
    plt.title(title)
    plt.xlabel("Utility Deviation")
    plt.ylabel("Lambda Values")
    plt.legend()
    model_analysis_file = os.path.join(save_dir, f"utility_analysis_{model_name}.png")
    if (not os.path.exists(model_analysis_file)):
        plt.savefig(model_analysis_file, dpi=600, bbox_inches="tight")
        print(f"Plot saved to {model_analysis_file}")
    plt.show()

    # --------------------------------------------------------------------------------------------
    # Estimate initial parameters for Slope and Intersect
    try:
        p0_slope = estimate_initial_params(X_tasks, y_lambda1_tasks)
        p0_intersect = estimate_initial_params(X_tasks, y_lambda2_tasks)

        # Fit the model to observed Slope values
        params1, _ = curve_fit(quotient_generalized, X_tasks, y_lambda1_tasks, p0=p0_slope)
        a1_opt, b1_opt, c1_opt = params1
        print(f"Optimal parameters for Slope: a={a1_opt:.2f}, b={b1_opt:.2f}, c={c1_opt:.2f}")

        # Fit the model to observed Intersect values
        params2, _ = curve_fit(quotient_generalized, X_tasks, y_lambda2_tasks, p0=p0_intersect)
        a2_opt, b2_opt, c2_opt = params2
        print(f"Optimal parameters for Intersect: a={a2_opt:.2f}, b={b2_opt:.2f}, c={c2_opt:.2f}")

        # Generate prediction values
        x_pred = np.linspace(min(X_tasks), max(X_tasks), 100)
        y_pred1 = quotient_generalized(x_pred, a1_opt, b1_opt, c1_opt)
        y_pred2 = quotient_generalized(x_pred, a2_opt, b2_opt, c2_opt)

        # Plot for tasks deviation fixed
        plt.figure(figsize=(10, 6))

        # Scatter plot for observed values
        plt.plot(X_tasks, y_lambda1_tasks, 'o', label="Slope (observed)", color="blue")
        plt.plot(X_tasks, y_lambda2_tasks, 'o', label="Intersect (observed)", color="orange")

        # Fitted curves
        plt.plot(x_pred, y_pred1, '-', label="Slope (predicted)", color="cyan")
        plt.plot(x_pred, y_pred2, '-', label="Intersect (predicted)", color="red")

        # Labels and title
        title = (f"Slope vs Intersect util. dev. = 0.0 "
         f"({copula_name}, {num_cluster1}, {num_cluster2}, "
         f"Model: {model}, Effort Constraint: {effort_part}, "
         f"Task Constraint: {task_part})")
        #title = f"Slope vs Intersect with fixed utility deviation = 0.0 ({copula_name}, {num_cluster1}, {num_cluster2})"
        plt.title(title)
        plt.xlabel("Tasks Deviation")
        plt.ylabel("Lambda Values")
        plt.legend()
        plt.show()
    except RuntimeError as e:
        print("Error - Quadratic Quotient Fit failed:", e)

    '''
    # --------------------------------------------------------------------------------------------
    # Estimate p0 for both datasets
    p0_1 = estimate_initial_p0(X_tasks, y_lambda1_tasks)
    p0_2 = estimate_initial_p0(X_tasks, y_lambda2_tasks)

    # Fit the model for y_lambda1_tasks
    try:
        params1, _ = curve_fit(rational_modified, X_tasks, y_lambda1_tasks, p0=p0_1)
        a1, b1, c1, d1, = params1
        print(f"Optimal parameters for Slope: a={a1:.2f}, b={b1:.2f}, c={c1:.2f}, d={d1:.2f}")

        # Fit the model for y_lambda2_tasks
        params2, _ = curve_fit(rational_modified, X_tasks, y_lambda2_tasks, p0=p0_2)
        a2, b2, c2, d2 = params2
        print(f"Optimal parameters for Intersect: a={a2:.2f}, b={b2:.2f}, c={c2:.2f}, d={d2:.2f}")

        # Generate smooth predictions for plotting
        x_pred = np.linspace(min(X_tasks), max(X_tasks), 100)
        y_pred1 = rational_modified(x_pred, a1, b1, c1, d1 )
        y_pred2 = rational_modified(x_pred, a2, b2, c2, d2 )

        # Plot observed and fitted values
        plt.figure(figsize=(10, 6))

        # Scatter plot of observed data
        plt.plot(X_tasks, y_lambda1_tasks, 'o', label="Slope (observed)", color="blue")
        plt.plot(X_tasks, y_lambda2_tasks, 'o', label="Intersect (observed)", color="orange")

        # Fitted curves
        plt.plot(x_pred, y_pred1, '-', label="Slope (predicted)", color="cyan")
        plt.plot(x_pred, y_pred2, '-', label="Intersect (predicted)", color="red")

        # Labels and title
        plt.title("Quadratic Quotient Fit for Slope and Intersect")
        plt.xlabel("Tasks Deviation")
        plt.ylabel("Lambda Values")
        plt.legend()
        plt.grid()

        # Show the plot
        plt.show()
    except RuntimeError as e:
        print("Error - Quadratic Generalized Fit failed:", e)
    '''

    # Generate the points that are yet to be simulated
    # Initialize lists to store the data
    completed_points = []
    failed_points = []
    completed_points.extend(results_df[['utility_deviation', 'tasks_deviation']].values.tolist())
    failed_points.extend(failed_df[['utility_deviation', 'tasks_deviation']].values.tolist())
    completed_points.extend(failed_points)
    utility_deviation_range = np.arange(-0.90, 0.90, 0.05) #np.arange(-0.13, 0.13, 0.01)
    tasks_deviation_range = np.arange(-0.90, 0.90, 0.05) #np.arange(-0.13, 0.13, 0.01)
    # Generate all possible (utility_deviation, tasks_deviation) pairs
    all_points = list(itertools.product(utility_deviation_range.round(ROUND_DECIMALS),
                                            tasks_deviation_range.round(ROUND_DECIMALS)))

    #all_points = [(x, y) for x in utility_deviation_range for y in tasks_deviation_range]
    completed_set = set(map(tuple, completed_points))
    failed_set = set(map(tuple, failed_df))
    remaining_points = [point for point in all_points if point not in completed_set and point not in failed_set]

    # Create the scatter plot
    plt.figure(figsize=(10, 10))
    if completed_points:
        plt.scatter(*zip(*completed_points), color='green', label='Completed')
    if failed_points:
        plt.scatter(*zip(*failed_points), color='red', label='Failed')
    if remaining_points:
        plt.scatter(*zip(*remaining_points), color='yellow', label='Remaining')

    plt.xlabel('Utility Deviation')
    plt.ylabel('Tasks Deviation')
    #title = 'Optimization Scenarios'
    title = (f"Optimization Scenarios."
         f"({copula_name}, {num_cluster1}, {num_cluster2}, "
         f"Model: {model}, Effort Constraint: {effort_part}, "
         f"Task Constraint: {task_part})")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()

    
    if (False):
        # Polynomial regression for lambda1 and lambda2 (tasks_deviation fixed)
        X_tasks = lambda_vs_tasks[["tasks_deviation"]]
        y_lambda1_tasks = lambda_vs_tasks["lambda1"]
        y_lambda2_tasks = lambda_vs_tasks["lambda2"]

        model_lambda1_tasks = GradientBoostingRegressor(n_estimators=30, max_depth=3, random_state=42)
        model_lambda1_tasks.fit(X_tasks, y_lambda1_tasks)

        model_lambda2_tasks = GradientBoostingRegressor(n_estimators=30, max_depth=3, random_state=42)
        model_lambda2_tasks.fit(X_tasks, y_lambda2_tasks)


        # Predictions for visualization
        X_tasks_range = np.linspace(X_tasks.min(), X_tasks.max(), 100).reshape(-1, 1)
        y_pred_lambda1_tasks = model_lambda1_tasks.predict(X_tasks_range)
        y_pred_lambda2_tasks = model_lambda2_tasks.predict(X_tasks_range)

        # Plot for tasks deviation fixed
        plt.figure(figsize=(10, 6))
        plt.plot(X_tasks, y_lambda1_tasks, 'o', label="Slope (observed)", color="blue")
        plt.plot(X_tasks_range, y_pred_lambda1_tasks, '-', label="Slope (regression)", color="darkblue")
        plt.plot(X_tasks, y_lambda2_tasks, 'o', label="Intersect (observed)", color="orange")
        plt.plot(X_tasks_range, y_pred_lambda2_tasks, '-', label="Intersect (regression)", color="darkorange")
        #title = f"Change in Lambda Values with Tasks Deviation (Utility Deviation = {fixed_deviation})"
        title = f"Slope Values vs Intersect Deviation ({copula_name}, {num_cluster1},{num_cluster2})"
        plt.title(title)
        plt.xlabel("Tasks Deviation")
        plt.ylabel("Lambda Values")
        plt.legend()

        model_analysis_file = os.path.join(save_dir, f"model_analysis_{model_name}.png")
        if (not os.path.exists(model_analysis_file)):
            plt.savefig(model_analysis_file, dpi=600, bbox_inches="tight")
            print(f"Plot saved to {model_analysis_file}")
        plt.show()  

        # Non-linear regression using Gradient Boosting for lambda1 and lambda2 (utility_deviation fixed)
        X_utility = lambda_vs_utility[["utility_deviation"]].values
        y_lambda1_utility = lambda_vs_utility["lambda1"].values
        y_lambda2_utility = lambda_vs_utility["lambda2"].values

        model_lambda1_utility = GradientBoostingRegressor(n_estimators=500, max_depth=3, random_state=42)
        model_lambda1_utility.fit(X_utility, y_lambda1_utility)

        model_lambda2_utility = GradientBoostingRegressor(n_estimators=500, max_depth=3, random_state=42)
        model_lambda2_utility.fit(X_utility, y_lambda2_utility)

        # Predictions for visualization
        X_utility_range = np.linspace(X_utility.min(), X_utility.max(), 100).reshape(-1, 1)
        y_pred_lambda1_utility = model_lambda1_utility.predict(X_utility_range)
        y_pred_lambda2_utility = model_lambda2_utility.predict(X_utility_range)

        # Plot for utility deviation fixed
        plt.figure(figsize=(10, 6))
        plt.plot(X_utility, y_lambda1_utility, 'o', label="Lambda1 (observed)", color="blue")
        plt.plot(X_utility_range, y_pred_lambda1_utility, '-', label="Lambda1 (regression)", color="darkblue")
        plt.plot(X_utility, y_lambda2_utility, 'o', label="Lambda2 (observed)", color="orange")
        plt.plot(X_utility_range, y_pred_lambda2_utility, '-', label="Lambda2 (regression)", color="darkorange")
        title = f"Change in Lambda Values with Utility Deviation (Tasks Deviation = {fixed_deviation})"
        plt.title(title)
        plt.xlabel("Utility Deviation")
        plt.ylabel("Lambda Values")
        plt.legend()
        file = "./images/" + title + f"{num_cluster1}-{num_cluster2}.png"
        plt.savefig(file, dpi=600, bbox_inches="tight")
        print(f"Plot saved to {file}")
        plt.show()

        # Spectrum of Lambda1 and Lambda2 for specific deviations
        representative_deviations = [-0.03,-0.02, -0.01, 0.0, 0.01, 0.02, 0.03]
        plt.figure(figsize=(10, 8))

        for deviation in representative_deviations:
            subset = results_df[np.isclose(results_df["tasks_deviation"], deviation, atol=1e-3)]
            plt.scatter(subset["lambda1"], subset["lambda2"], label=f"Tasks Deviation = {deviation:.2f}")

        # Add the special point (1, 0)
        plt.scatter([1], [0], color="red", label="(Lambda1=1, Lambda2=0)", s=100, marker="x")

        title = "Spectrum of Lambda1 and Lambda2 for Tasks Deviations"
        plt.title(title)
        plt.xlabel("Lambda1")
        plt.ylabel("Lambda2")
        plt.legend()
        plt.grid()
        file = "./images/" + title + f"{num_cluster1}-{num_cluster2}.png"
        plt.savefig(file, dpi=600, bbox_inches="tight")
        print(f"Plot saved to {file}")
        plt.show()