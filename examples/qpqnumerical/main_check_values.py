import csv
import os
from bivariate_distribution import Bidistribution
from qpq_optimization_system import QPQOptimizationSystem

# Main function to run the scenarios
if __name__ == "__main__":
    debug = True
    save_dir = "./"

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

    # Values for num_cluster2
    num_cluster2_values = [1, 2, 3, 4]

    # List to store results
    results = []
    # Iterate over the values of num_cluster2
    for num_cluster2 in num_cluster2_values:
        # Iterate over the values of num_cluster1 from 1 to num_cluster2
        for num_cluster1 in range(1, num_cluster2 + 1):
            # Parameters for the beta distributions (alpha and beta)
            #num_cluster1 = 1
            #num_cluster2 = 4
            alpha_x, beta_x = 1, num_cluster1  # Parameters for x
            alpha_y, beta_y = 1, num_cluster2  # Parameters for y
            print(f"Solution for clusters: {beta_x}, {beta_y}")

            goal_utils = (beta_y + 1)/(beta_x + 1)
            goal_tasks = (beta_y)/(beta_x + beta_y)
            print(f"\tTheoretical goals Utility: {goal_utils}, Tasks: {goal_tasks}")

            # Create an instance of the bivariate distribution
            bidistribution = Bidistribution(alpha_x, beta_x, alpha_y, beta_y, copula_type=copula, theta=theta)

            lambda1_optimal, lambda2_optimal = 1, 0
            
            # Create the optimization system with Min model and specific constraints
            qpq_system = QPQOptimizationSystem(
                            model_type="min",
                            effort_constraint="percentage_of_others",
                            task_constraint="percentage_of_total",
                            bidistribution=bidistribution,
                            goal_utils = goal_utils,
                            goal_tasks = goal_tasks
            )

            # Evaluate objective and constraints at the solution
            obj_value = qpq_system.total_effort([lambda1_optimal, lambda2_optimal])
            constraint_effort_value = qpq_system.effort_constraint_func([lambda1_optimal, lambda2_optimal])
            constraint_tasks_value = qpq_system.task_constraint_func([lambda1_optimal, lambda2_optimal])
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
            num_cluster1, num_cluster2, lambda1_optimal, lambda2_optimal, obj_value, constraint_effort_value, constraint_tasks_value,
            effort1, effort2, effort1/effort2, effort2/effort1, effort1/obj_value, effort2/obj_value,
            qpq_system.model.tasks_player1(lambda1_optimal, lambda2_optimal), qpq_system.model.tasks_player2(lambda1_optimal, lambda2_optimal)
        ])

# Write results to a CSV file
csv_file_path = os.path.join(save_dir, 'results.csv')
with open(csv_file_path, 'w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow([
        'num_cluster1', 'num_cluster2', 'lambda1_optimal', 'lambda2_optimal', 'obj_value', 'constraint_effort_value', 'constraint_tasks_value',
        'effort1', 'effort2', 'effort1/effort2', 'effort2/effort1', '%effort1', '%effort2',
        'tasks1', 'tasks2'
    ])
    writer.writerows(results)