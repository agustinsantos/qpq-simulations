import csv
import os
from bivariate_distribution import Bidistribution
from qpq_optimization_system import QPQOptimizationSystem

# Main function to run the scenarios
if __name__ == "__main__":
    debug = True
    save_dir = "./optimal_results/"
    model = "min"
    effort_constraint="percentage_of_others"
    #task_constraint="percentage_of_total"
    task_constraint="percentage_of_others"
    model_name = f"model_{model}_effort_{effort_constraint}_tasks_{task_constraint}"

    # Ensure the save directory exists
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # Clayton copula parameter (positive for positive dependence)
    # If theta = 0 we obtain the independence copula.
    theta = 0
    if (theta == 0):
        copula = 'independent'
        copula_name = f"{copula}"
    else:
        copula = 'clayton'
        copula_name = f"{copula}-{theta}"

    # Possible values for model, effort_constraint, and task_constraint
    models = ["min", "max"]
    effort_constraints = ["percentage_of_others", "percentage_of_total"]
    task_constraints = ["percentage_of_others", "percentage_of_total"]

    # Values for num_cluster2
    num_cluster2_values = [1, 2, 3, 4]
    lambda1_optimal, lambda2_optimal = 1, 0

    # List to store results
    results = []

    # Iterate over the values of num_cluster2
    for num_cluster2 in num_cluster2_values:
        # Iterate over the values of num_cluster1 from 1 to num_cluster2
        for num_cluster1 in range(1, num_cluster2 + 1):
            print(f"Solution for clusters: {num_cluster1}, {num_cluster2}")

            # Iterate over all combinations of model, effort_constraint, and task_constraint
            for model in models:

                # If X_1, X_2, ..., X_n are independent random variables uniformly distributed in [0,1], 
                # then the distributions of their minimum and maximum are:

                # Minimum: M = min(X_1, X_2, ..., X_n)
                # CDF: F_M(x) = 1 - (1 - x)^n, for 0 <= x <= 1
                # PDF: f_M(x) = n * (1 - x)^(n-1), for 0 <= x <= 1
                # This follows a Beta(1, n) distribution.

                # Maximum: M = max(X_1, X_2, ..., X_n)
                # CDF: F_M(x) = x^n, for 0 <= x <= 1
                # PDF: f_M(x) = n * x^(n-1), for 0 <= x <= 1
                # This follows a Beta(n, 1) distribution.
                if (model == "min"):
                    # Parameters for the beta distributions (alpha and beta)
                    alpha_x, beta_x = 1, num_cluster1  # Parameters for x
                    alpha_y, beta_y = 1, num_cluster2  # Parameters for y
                else:
                    # Parameters for the beta distributions (alpha and beta)
                    alpha_x, beta_x = num_cluster1, 1  # Parameters for x
                    alpha_y, beta_y = num_cluster2, 1  # Parameters for y
                
                # Create an instance of the bivariate distribution
                bidistribution = Bidistribution(alpha_x, beta_x, alpha_y, beta_y, copula_type=copula, theta=theta)
                
                plot_file = save_dir + f"joint_distribution_{model_name}_{num_cluster1}_{num_cluster2}_plot.png"
                if (not os.path.exists(plot_file)):
                    # Generate random samples for x and y
                    n_samples = 10000

                    # Call the function to plot the joint distribution and optionally save the plot
                    bidistribution.plot_joint_distribution(n_samples, save_as=plot_file)

                for effort_constraint in effort_constraints:
                    for task_constraint in task_constraints:

                        model_name = f"{copula_name}_{model}_effort_{effort_constraint}_tasks_{task_constraint}"

                        #goal_utils = (beta_y + 1)/(beta_x + 1)
                        #goal_tasks = (beta_y)/(beta_x + beta_y)
                        goal_utils, goal_tasks = QPQOptimizationSystem.get_optimal_goals(model, effort_constraint, task_constraint, num_cluster1, num_cluster2)
                        
                        # Create the optimization system with Min model and specific constraints
                        qpq_system = QPQOptimizationSystem(
                                        model_type=model,
                                        effort_constraint=effort_constraint,
                                        task_constraint=task_constraint,
                                        bidistribution=bidistribution,
                                        goal_utils = goal_utils,
                                        goal_tasks = goal_tasks
                        )

                        # Evaluate objective and constraints at the solution
                        obj_value = qpq_system.total_effort([lambda1_optimal, lambda2_optimal])
                        constraint_effort_value = qpq_system.effort_constraint_func([lambda1_optimal, lambda2_optimal])
                        constraint_tasks_value = qpq_system.task_constraint_func([lambda1_optimal, lambda2_optimal])
                        print(f"\tTheoretical goals Utility: {goal_utils}, Tasks: {goal_tasks}")
                        print(f"\tOptimal lambda1: {lambda1_optimal}, Optimal lambda2: {lambda2_optimal}")
                        print(f"\tObjective value: {obj_value:.8f}")
                        print(f"\tConstraint utility: {constraint_effort_value:.8f}")
                        print(f"\tConstraint tasks: {constraint_tasks_value:.8f}")

                        effort1 = qpq_system.model.effort_player1(lambda1_optimal, lambda2_optimal)
                        effort2 = qpq_system.model.effort_player2(lambda1_optimal, lambda2_optimal)
                        print(f"\tEffort 1: {effort1:.8f}, Effort 2: {effort2:.8f}")
                        print(f"\tEffort 1/Effort 2: {effort1/effort2:.8f}, Effort 2/Effort 1: {effort2/effort1:.8f}")
                        print(f"\t%Effort 1: {effort1/obj_value:.8f}, %Effort 2: {effort2/obj_value:.8f}")
                        print(f"\tTasks 1: {qpq_system.model.tasks_player1(lambda1_optimal, lambda2_optimal):.8f}, Tasks 2: {qpq_system.model.tasks_player2(lambda1_optimal, lambda2_optimal):.8f}")

                        # Store results in the list
                        results.append([
                            model, copula_name, effort_constraint, task_constraint,
                            num_cluster1, num_cluster2,
                            goal_utils, goal_tasks,
                            lambda1_optimal, lambda2_optimal, 
                            obj_value, constraint_effort_value, constraint_tasks_value,
                            effort1, effort2, effort1/effort2, effort2/effort1, effort1/obj_value, effort2/obj_value,
                            qpq_system.model.tasks_player1(lambda1_optimal, lambda2_optimal), qpq_system.model.tasks_player2(lambda1_optimal, lambda2_optimal)
                        ])

    # Write (append) results to a CSV file
    csv_file_path = os.path.join(save_dir, f'results.csv')
    with open(csv_file_path, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([
            'model','copula_name', 'effort_constraint','task_constraint','num_cluster1', 'num_cluster2', 
            'goal_utils', 'goal_tasks', 'lambda1_optimal', 'lambda2_optimal', 'obj_value', 'constraint_effort_value', 'constraint_tasks_value',
            'effort1', 'effort2', 'effort1/effort2', 'effort2/effort1', '%effort1', '%effort2',
            'tasks1', 'tasks2'
        ])
        writer.writerows(results)