import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import itertools
from scipy.stats import uniform, beta, gaussian_kde
from scipy.integrate import dblquad
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

from datageneration import generate_independent_samples

# Function defined inside the integral
def tasks1(theta1, theta2):
    return 1  # number of tasks 1

def tasks2(theta1, theta2):
    return 1  # number of tasks 2

def effort1(theta1, theta2):
    return theta1  # effort 1

def effort2(theta1, theta2):
    return theta2  # effort 2

def clayton_copula_density(u, v, theta):
    """ Clayton copula density function """
    if theta == 0:
        return 1  # Reduces to independence
    factor = (theta + 1) * (u * v) ** (-theta - 1)
    denominator = (u ** -theta + v ** -theta - 1) ** (-2 - 1/theta)
    return factor * denominator

def joint_density(x, y, theta, alpha_x, beta_x, alpha_y, beta_y):
    """ Joint density using Clayton copula and Beta marginals """
    # Marginal Beta densities (alpha_x = alpha_y = 1)
    #marginal_x = beta.pdf(x, alpha_x, beta_x)
    #marginal_y = beta.pdf(y, alpha_y, beta_y)
    f_x = beta_x * x**(beta_x - 1)
    f_y = beta_y * y**(beta_y - 1)

    # Transform x, y to uniform [0,1]
    u, v = beta.cdf(x, alpha_x, beta_x), beta.cdf(y, alpha_y, beta_y)

    # Compute Clayton copula density
    c_theta = clayton_copula_density(u, v, theta)
    return f_x * f_y * c_theta

# Define the integrand function inside the double integral
def pi(x, y):
    if (x > 0 and x < 1) and (y > 0 and y < 1):
        return joint_density(x, y, theta, alpha_x, beta_x, alpha_y, beta_y) # Evaluate the probability density at (x, y)
    else:
        return 0
    
# Define the combined constraint function
def combined_constraint(params):
    lambda1, lambda2 = params  # Parameters to optimize
    # Compute the individual constraints
    constraint1 = constrained_tasks_integral(params)
    constraint2 = constraint_effort_integral(params)
    # Combine into a single constraint
    return constraint1 - constraint2 #abs(constraint1) - abs(constraint2)

# Define the double integral with the constraint for tasks
def tasks_integral1(lambda1, lambda2):
    result, _ = dblquad(
        lambda theta2, theta1: tasks1(theta1, theta2) * pi(theta1, theta2),  # Function to integrate
        0, 1,  # Outer integral limits (theta1)
        lambda theta1: max(0, lambda1 * theta1 + lambda2),  lambda theta1: 1  # Inner integral limits (theta2)
    )
    return result

def constrained_tasks_integral(params):
    lambda1, lambda2 = params  # Parameters to optimize
    return (tasks_integral1(lambda1, lambda2) - goal_tasks)**2   # Must be equal to goal_tasks

# Define the constraint integral
def constraint_effort_integral(params):
    lambda1, lambda2 = params  # Parameters to optimize
    # Calculate both integrals
    left_integral = integral_1(lambda1, lambda2)
    right_integral = integral_2(lambda1, lambda2)
    # New constraint: left_integral / (left_integral + right_integral)
    #ratio = left_integral / (left_integral + right_integral)
    # Avoid division by zero
    if (abs(right_integral) <= 1e-8):
        return 1e+18
    
    ratio = left_integral / right_integral
    return (ratio - goal_utils)**2  # Must be equal to goal_utils

# Define the first integral component of the equation
def integral_1(lambda1, lambda2):
    result, _ = dblquad(
        lambda theta2, theta1: effort1(theta1, theta2) * pi(theta1, theta2),  # Inner function
        0, 1,  # Limits of theta1
        lambda theta1: max(0, lambda1 * theta1 + lambda2), lambda theta1: 1 # Limits of theta2 (using psi)
    )
    return result

# Define the second integral component of the equation
def integral_2(lambda1, lambda2):
    result, _ = dblquad(
        lambda theta1, theta2: effort2(theta1, theta2) * pi(theta1, theta2),  # Inner function
        0, 1,  # Limits of theta2
        lambda theta2: max(0, (theta2 - lambda2)/lambda1), lambda theta2: 1,  # Limits of theta1 (using inverse psi)
    )
    return result

# Define the full equation to minimize
# Lagrangian to combine objective function and constraint
def lagrangian(params):
    lambda1, lambda2 = params  # Parameters to optimize
    # Compute integrals
    obj_function = integral_1(lambda1, lambda2) + integral_2(lambda1, lambda2)
    # Combine into Lagrangian
    function_value = obj_function
    print(f"lambda1={lambda1:.4f}, lambda2={lambda2:.4f}, Objetive={function_value:.4f}")
    return function_value  # Minimize this


# Main function to run the scenarios
if __name__ == "__main__":
    debug = True

    # Clayton copula parameter (positive for positive dependence)
    # If theta = 0 we obtain the independence copula.
    theta = 1

    # Parameters for the beta distributions (alpha and beta)
    num_cluster1 = 1
    num_cluster2 = 1
    alpha_x, beta_x = 1, num_cluster1  # Parameters for x
    alpha_y, beta_y = 1, num_cluster2  # Parameters for y

    result_file_path = f"lambda_optimization_results-clayton-{theta}-{num_cluster1}-{num_cluster2}.csv"
    
    # Set the range and step size for deviations
    utility_deviation_range = np.arange(-0.2, 0.2, 0.0025)
    if 0.0 not in utility_deviation_range:
        utility_deviation_range = np.sort(np.append(utility_deviation_range, 0.0))
    
    tasks_deviation_range = np.arange(-0.2, 0.2, 0.0025)
    if 0.0 not in tasks_deviation_range:
        tasks_deviation_range = np.sort(np.append(tasks_deviation_range, 0.0))

    # Generate all possible (utility_deviation, tasks_deviation) pairs
    all_scenarios = list(itertools.product(utility_deviation_range, tasks_deviation_range))

    # Sort pairs by their distance to (0,0)
    all_scenarios = sorted(all_scenarios, key=lambda x: abs(x[0]) + abs(x[1]))

    # Generate random samples for x and y
    n_samples = 10000
    
    # Scenario 1: Independent with marginals
    #marginals = [uniform(loc=0, scale=1), uniform(loc=0, scale=1)]
    marginals = [beta(alpha_x, beta_x), beta(alpha_y,beta_y)]
    samples = generate_independent_samples(n_samples, marginals)

    # Fit the KDE
    #kde = gaussian_kde(samples)

    # Visualize the KDE
    x_grid = np.linspace(0, 1, 100)  # Define grid range for x
    y_grid = np.linspace(0, 1, 100)  # Define grid range for y
    X, Y = np.meshgrid(x_grid, y_grid)
    Z = np.array([[pi(x, y) for x in x_grid] for y in y_grid])
    #Z = kde([X.ravel(), Y.ravel()]).reshape(X.shape)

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

    # Create a joint plot with seaborn
    sns.set_theme(style="whitegrid")

    # Plot
    joint_plot = sns.JointGrid(x=sample_x, y=sample_y, marginal_ticks=True)
    joint_plot.plot_joint(sns.kdeplot, cmap="viridis", levels=20, fill=False, linewidths=2)
    joint_plot.plot_marginals(sns.kdeplot, fill=True, color="skyblue", alpha=0.5)

    # Add titles and labels
    joint_plot.set_axis_labels("X (Beta Distribution)", "Y (Beta Distribution)")
    plt.suptitle("Bivariate KDE with Marginal Distributions", y=1.02)
    plt.show()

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

    use_real_constraints = True
    if (use_real_constraints):
        cons = [{'type':'eq', 'fun': lambda params: constrained_tasks_integral(params)},
                {'type':'eq', 'fun': lambda params: constraint_effort_integral(params)}]
    else:
        cons = [{'type': 'eq', 'fun': lambda params: combined_constraint(params)}]

    # Iterate through scenarios in the sorted order
    for utility_deviation, tasks_deviation in all_scenarios:
        if (utility_deviation, tasks_deviation) in completed_scenarios:
            continue  # Skip already processed scenarios

        goal_utils = (beta_y + 1) / (beta_x + 1) + utility_deviation
        goal_tasks = (beta_y) / (beta_x + beta_y) + tasks_deviation
        print(f"Trying with goal_utils={goal_utils:.2f}, goal_tasks={goal_tasks:.2f}")

        output_file = f"./images/Independent_B({alpha_x},{beta_x})-B({alpha_y},{beta_y})_U{goal_utils:.4f}_T{goal_tasks:.4f}.png"

        # Initial guesses for lambda1, lambda2
        initial_guess = [0.80, 0.20]  # [lambda1, lambda2]

        # Solve for the lambda1 that minimizes the equation
        #solution = minimize(lagrangian, initial_guess, constraints=cons, tol=1e-3, 
        #                    method='COBYQA', options={'feasibility_tol':1e-3, 'initial_tr_radius':2/10})

        solution = minimize(lagrangian, initial_guess, constraints=cons, tol=1e-12,
                            method='SLSQP', options={'ftol':1e-8, 'disp':True})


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
                    "objective": lagrangian([lambda1_optimal, lambda2_optimal]),
                    "effort1": integral_1(lambda1_optimal, lambda2_optimal),
                    "effort2": integral_2(lambda1_optimal, lambda2_optimal),
                    "tasks1": tasks_integral1(lambda1_optimal, lambda2_optimal),
                    "tasks2": 1 - tasks_integral1(lambda1_optimal, lambda2_optimal),
                    "constraint1": constrained_tasks_integral([lambda1_optimal, lambda2_optimal]),
                    "constraint2": constraint_effort_integral([lambda1_optimal, lambda2_optimal])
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
                obj_value = lagrangian([lambda1_optimal, lambda2_optimal])
                constraint1_value = constrained_tasks_integral([lambda1_optimal, lambda2_optimal])
                constraint2_value = constraint_effort_integral([lambda1_optimal, lambda2_optimal])
                print(f"Optimal lambda1: {lambda1_optimal}, Optimal lambda2: {lambda2_optimal}")
                print(f"Objective value: {obj_value:.8f}")
                print(f"Constraint 1 value: {constraint1_value:.8f}")
                print(f"Constraint 2 value: {constraint2_value:.8f}")

                val_effort1 = integral_1(lambda1_optimal, lambda2_optimal)
                val_effort2 = integral_2(lambda1_optimal, lambda2_optimal)
                print(f"Effort 1: {val_effort1:.8f}, Effort 2: {val_effort2:.8f}")
                print(f"Effort 1/Effort 2: {val_effort1/val_effort2:.8f}, Effort 2/Effort 1: {val_effort2/val_effort1:.8f}")
                print(f"%Effort 1: {val_effort1/obj_value:.8f}, %Effort 2: {val_effort2/obj_value:.8f}")
                print(f"Tasks 1: {tasks_integral1(lambda1_optimal, lambda2_optimal):.8f}, Tasks 2: { 1 - tasks_integral1(lambda1_optimal, lambda2_optimal):.8f}")
                
            # Plot the bivariate KDE with solution line
            sns.set_theme(style="whitegrid")

            joint_kde = sns.JointGrid(x=samples[0], y=samples[1], marginal_ticks=True)
            joint_kde.plot_joint(sns.kdeplot, cmap="viridis", levels=50, fill=True)
            joint_kde.plot_marginals(sns.kdeplot, fill=True, color="skyblue", alpha=0.5)
            
            # Add the solution line
            x_vals = np.linspace(0, 1, 100)
            y_vals = lambda1_optimal * x_vals + lambda2_optimal
            joint_kde.ax_joint.plot(x_vals, y_vals, color="red", label="Optimal Line")

            # Labels and legend
            joint_kde.set_axis_labels("X", "Y")
            plt.suptitle("Bivariate KDE with Solution Line", y=1.02)
            plt.legend()
            # Save to file if specified
            if output_file is not None:
                #plt.savefig(output_file, dpi=600, bbox_inches="tight")
                print(f"Plot saved to {output_file}")
            else:
                plt.show()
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
    title = f"Lambda Values vs Utility Deviation (Clayton{theta} {num_cluster1},{num_cluster2})"
    plt.title(title)
    plt.legend()
    file = "./images/" + title+".png"
    plt.savefig(file, dpi=600, bbox_inches="tight")
    print(f"Plot saved to {file}")
    plt.show()