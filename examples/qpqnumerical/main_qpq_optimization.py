import numpy as np
import pandas as pd
import os
import itertools

from bivariate_distribution import Bidistribution
from qpq_optimization_system import QPQOptimizationSystem

def load_completed_scenarios(file_path, expected_columns):
    """Load completed scenarios from a given file and return a set of (utility_deviation, tasks_deviation)."""
    if os.path.exists(file_path):
        print(f"Loading existing results from {file_path}")
        df = pd.read_csv(file_path)

        # Ensure the loaded data contains expected columns
        if not set(expected_columns).issubset(df.columns):
            raise ValueError(f"CSV file {file_path} does not have the expected columns.")

        # Round values before storing in the set
        return set(zip(
            df["utility_deviation"].round(ROUND_DECIMALS),
            df["tasks_deviation"].round(ROUND_DECIMALS)
        ))
    return set()


# Main function to run the scenarios
if __name__ == "__main__":
    # Define precision for rounding
    ROUND_DECIMALS = 5
    EXPLORATION_MARGIN = 0.03

    debug = False
    save_dir = "./optimization_results2/"
    # Ensure the save directory exists
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # Define expected columns
    expected_columns = [
        'model','copula_name', 'effort_constraint','task_constraint',
        "num_cluster1", "num_cluster2", "optimal_goal_utility", "optimal_goal_tasks", 
        "actual_goal_utility", "actual_goal_tasks", "utility_deviation", "tasks_deviation",
        "lambda1", "lambda2", "objective", "effort1", "effort2", 
        "tasks1", "tasks2", "constraint1", "constraint2"
    ]
    failed_expected_columns = [
        'model','copula_name', 'effort_constraint','task_constraint',
        "num_cluster1", "num_cluster2", "optimal_goal_utility", "optimal_goal_tasks", 
        "actual_goal_utility", "actual_goal_tasks", "utility_deviation", "tasks_deviation"
    ]

    # Possible values for model, effort_constraint, and task_constraint
    models = ["max"] #,"min"]
    effort_constraints = ["percentage_of_others", "percentage_of_total"]
    task_constraints = ["percentage_of_others", "percentage_of_total"]
   
    # TODO - Implement other alternatives for the optimization
    effort_constraint="percentage_of_others"
    task_constraint="percentage_of_others"

    # Clayton copula parameter (positive for positive dependence)
    # If theta = 0 we obtain the independence copula.
    theta = 0
    if (theta == 0):
        copula = 'independent'
        copula_name = f"{copula}"
    else:
        copula = 'clayton'
        copula_name = f"{copula}-{theta}"

    # Generate all combinations of num_cluster1 and num_cluster2
    num_cluster_values = [(1,1), (1,2)] #, (2,2), (1,3), (3,3)]
    #num_cluster_values = [(num_cluster1, num_cluster2) for num_cluster2 in range(1, 4) for num_cluster1 in range(1, num_cluster2 + 1)]
    
    # Iterate over all combinations of model, effort_constraint, and task_constraint
    for model in models:
        # Iterate over the values of num_cluster1 and num_cluster2
        for num_cluster1, num_cluster2 in num_cluster_values:
            if (model == "min"):
                # Parameters for the beta distributions (alpha and beta)
                alpha_x, beta_x = 1, num_cluster1  # Parameters for x
                alpha_y, beta_y = 1, num_cluster2  # Parameters for y
            else:
                # Parameters for the beta distributions (alpha and beta)
                alpha_x, beta_x = num_cluster1, 1  # Parameters for x
                alpha_y, beta_y = num_cluster2, 1  # Parameters for y

            model_name = f"{copula_name}_{model}_effort_{effort_constraint}_tasks_{task_constraint}_{num_cluster1}_{num_cluster2}"

            result_file_path = os.path.join(save_dir, f"optimization_results_{model_name}.csv")
            failed_result_file_path = os.path.join(save_dir, f"optimization_failed_{model_name}.csv")

            # Create an instance of the bivariate distribution
            # TODO Scenario: Independent with marginals
            bidistribution = Bidistribution(alpha_x, beta_x, alpha_y, beta_y, copula_type=copula, theta=theta)

            plot_file = os.path.join(save_dir, f"joint_distribution_{model_name}_{num_cluster1}_{num_cluster2}_plot.png")
            if (not os.path.exists(plot_file)):
                # Generate random samples for x and y
                n_samples = 10000

                # Call the function to plot the joint distribution and optionally save the plot
                bidistribution.plot_joint_distribution(n_samples, save_as=plot_file)
                
            # Set the range and step size for deviations
            utility_deviation_range = np.arange(-0.90, 0.90, 0.05) #np.arange(-0.13, 0.13, 0.01)
            if 0.0 not in utility_deviation_range:
                utility_deviation_range = np.sort(np.append(utility_deviation_range, 0.0))
            
            tasks_deviation_range = np.arange(-0.90, 0.90, 0.05) #np.arange(-0.13, 0.13, 0.01)
            if 0.0 not in tasks_deviation_range:
                tasks_deviation_range = np.sort(np.append(tasks_deviation_range, 0.0))

            # Generate all possible (utility_deviation, tasks_deviation) pairs
            all_scenarios = list(itertools.product(utility_deviation_range.round(ROUND_DECIMALS),
                                                   tasks_deviation_range.round(ROUND_DECIMALS)))

            # Sort pairs by their distance to (0,0)
            all_scenarios = sorted(all_scenarios, key=lambda x: x[0]*x[0] + x[1]*x[1])

            # Load completed scenarios from both success and failed files
            successful_scenarios = load_completed_scenarios(result_file_path, expected_columns)
            completed_scenarios = successful_scenarios | load_completed_scenarios(failed_result_file_path, failed_expected_columns)  # Merge both sets

            # Parameters
            save_every = 3  # Save every 3 iterations

            # List to store results
            results = []
            failed_results = []

            # Iterate through scenarios in the sorted order
            for utility_deviation, tasks_deviation in all_scenarios:
                # Round before checking existence
                utility_dev = round(utility_deviation, ROUND_DECIMALS)
                tasks_dev = round(tasks_deviation, ROUND_DECIMALS)
                scenario_key = (utility_dev, tasks_dev)
                if scenario_key in completed_scenarios:
                    continue  # Skip already processed scenarios
                
                print(f"Processing scenario:{scenario_key}, number of completed scenarios: {len(completed_scenarios)}")
                print(f"Copula: {copula_name}, Model: {model}, Effort constraint: {effort_constraint}, Task constraint: {task_constraint}")
                print(f"\tClusters: {num_cluster1}, {num_cluster2}; Utility deviation: {utility_deviation}, Tasks deviation: {tasks_deviation}")

                # Calculate the optimal goals
                optimal_goal_utility, optimal_goal_tasks = QPQOptimizationSystem.get_optimal_goals(model, effort_constraint, task_constraint, num_cluster1, num_cluster2)
                
                # Calculate the actual goal values
                goal_utility = optimal_goal_utility + utility_deviation
                goal_tasks = optimal_goal_tasks + tasks_deviation
                print(f"\tTrying with goal_utils={goal_utility:.2f}, goal_tasks={goal_tasks:.2f}")

                output_file = f"./images/{model_name}_{copula_name}_B({alpha_x},{beta_x})-B({alpha_y},{beta_y})_U{goal_utility:.4f}_T{goal_tasks:.4f}.png"

                # Initial guesses for lambda1, lambda2
                initial_guess = [0.80, 0.20]  # [lambda1, lambda2]

                # Create the optimization system with Min model and specific constraints
                qpq_system = QPQOptimizationSystem(
                    model_type=model,
                    effort_constraint=effort_constraint,
                    task_constraint=task_constraint,
                    bidistribution=bidistribution,
                    goal_utils = goal_utility,
                    goal_tasks = goal_tasks
                )
                # Solve for the lambda1 that minimizes the system equation
                solution = qpq_system.optimize(initial_guess)

                # Check the result
                if solution.success:
                    lambda1_optimal, lambda2_optimal = solution.x
                    print(f"\tOptimal lambda1: {lambda1_optimal}, Optimal lambda2: {lambda2_optimal}")
                    results.append({
                            'model': model,
                            'copula_name': copula_name,
                            'effort_constraint': effort_constraint,
                            'task_constraint': task_constraint,
                            "num_cluster1": num_cluster1, "num_cluster2": num_cluster2,
                            "optimal_goal_utility": optimal_goal_utility, "optimal_goal_tasks": optimal_goal_tasks, 
                            "actual_goal_utility": goal_utility, "actual_goal_tasks": goal_tasks,
                            "utility_deviation": round(utility_deviation, ROUND_DECIMALS),
                            "tasks_deviation": round(tasks_deviation, ROUND_DECIMALS),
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
                        print(f"\tEffort 1: {val_effort1:.8f}, Effort 2: {val_effort2:.8f}")
                        print(f"\tEffort 1/Effort 2: {val_effort1/val_effort2:.8f}, Effort 2/Effort 1: {val_effort2/val_effort1:.8f}")
                        print(f"\t%Effort 1: {val_effort1/obj_value:.8f}, %Effort 2: {val_effort2/obj_value:.8f}")
                        print(f"\tTasks 1: {qpq_system.model.tasks_player1(lambda1_optimal, lambda2_optimal):.8f}, Tasks 2: {qpq_system.model.tasks_player2(lambda1_optimal, lambda2_optimal):.8f}")           
                else:
                    print("\tFailed to find a solution.")
                    failed_results.append({
                            'model': model,
                            'copula_name': copula_name,
                            'effort_constraint': effort_constraint,
                            'task_constraint': task_constraint,
                            "num_cluster1": num_cluster1, "num_cluster2": num_cluster2,
                            "optimal_goal_utility": optimal_goal_utility, "optimal_goal_tasks": optimal_goal_tasks, 
                            "actual_goal_utility": goal_utility, "actual_goal_tasks": goal_tasks,
                            "utility_deviation": round(utility_deviation, ROUND_DECIMALS),
                            "tasks_deviation": round(tasks_deviation, ROUND_DECIMALS)
                            })
                    
                    # Save results periodically
                    if len(failed_results) >= save_every:
                        failed_results_df = pd.DataFrame(failed_results)
                        
                        # Ensure the correct column order
                        failed_results_df = failed_results_df.reindex(columns=expected_columns)

                        failed_results_df.to_csv(failed_result_file_path, mode="a", header=not os.path.exists(failed_result_file_path), index=False)
                        failed_results = []  # Clear buffer

            # Save any remaining results
            if results:
                results_df = pd.DataFrame(results)
                results_df = results_df.reindex(columns=expected_columns)
                results_df.to_csv(result_file_path, mode="a", header=not os.path.exists(result_file_path), index=False)

                # Save any failed results
            if failed_results:
                failed_results_df = pd.DataFrame(failed_results)
                failed_results_df.to_csv(failed_result_file_path, mode="a", header=not os.path.exists(failed_result_file_path), index=False)
    '''     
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
            print("Slope coefficients:")
            print(model_lambda1.named_steps["linearregression"].coef_)
            print("\nIntersect coefficients:")
            print(model_lambda2.named_steps["linearregression"].coef_)

            # Plot results and predictions
            sns.scatterplot(x="utility_deviation", y="lambda1", data=results_df, label="Slope")
            sns.scatterplot(x="utility_deviation", y="lambda2", data=results_df, label="Intersect", color="orange")
            title = f"Slope Values vs Intersect Deviation ({copula_name}, {num_cluster1},{num_cluster2})"
            plt.title(title)
            plt.legend()
            file = f"./images/{model_name}_" + title + ".png"
            plt.savefig(file, dpi=600, bbox_inches="tight")
            print(f"Plot saved to {file}")
            plt.show()
    '''