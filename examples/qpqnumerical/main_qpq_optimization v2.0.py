import numpy as np
import pandas as pd
import os
import itertools

from bivariate_distribution import Bidistribution
from qpq_optimization_system import QPQOptimizationSystem

# Constants
ROUND_DECIMALS = 5
EXPLORATION_MARGIN = 0.03
SAVE_EVERY = 5  # Save every 5 iterations
SAVE_DIR = "./optimization_results/"

def ensure_directory(directory):
    """Ensure the save directory exists."""
    if not os.path.exists(directory):
        os.makedirs(directory)

def load_completed_scenarios(file_path, expected_columns):
    """Load completed scenarios from a given file and return a set of (utility_deviation, tasks_deviation)."""
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        if not set(expected_columns).issubset(df.columns):
            raise ValueError(f"CSV file {file_path} does not have the expected columns.")
        return set(zip(
            df["utility_deviation"].round(ROUND_DECIMALS),
            df["tasks_deviation"].round(ROUND_DECIMALS)
        ))
    return set()

def is_within_useful_area(utility_dev, tasks_dev, min_util, max_util, min_tasks, max_tasks):
    """Check if a scenario is inside the estimated useful rectangle."""
    return min_util <= utility_dev <= max_util and min_tasks <= tasks_dev <= max_tasks

def update_rectangle(successful_scenarios, utility_dev, tasks_dev, success=True):
    """Dynamically adjust the useful rectangle based on new results."""
    global min_util, max_util, min_tasks, max_tasks

    if success:
        min_util = min(x[0] for x in successful_scenarios) - EXPLORATION_MARGIN
        max_util = max(x[0] for x in successful_scenarios) + EXPLORATION_MARGIN
        min_tasks = min(x[1] for x in successful_scenarios) - EXPLORATION_MARGIN
        max_tasks = max(x[1] for x in successful_scenarios) + EXPLORATION_MARGIN
    else:
        buffer = 0.01  # Small buffer to prevent too early cutoffs
        min_util, max_util = (min_util + buffer if utility_dev < min_util else min_util,
                              max_util - buffer if utility_dev > max_util else max_util)
        min_tasks, max_tasks = (min_tasks + buffer if tasks_dev < min_tasks else min_tasks,
                                max_tasks - buffer if tasks_dev > max_tasks else max_tasks)
    
    print(f"Updated Useful Rectangle: Utility [{min_util}, {max_util}], Tasks [{min_tasks}, {max_tasks}]")

def generate_scenarios():
    """Generate all possible (utility_deviation, tasks_deviation) pairs sorted by distance to (0,0)."""
    utility_range = np.sort(np.append(np.arange(-0.2, 0.2, 0.01), 0.0))
    tasks_range = np.sort(np.append(np.arange(-0.2, 0.2, 0.01), 0.0))
    return sorted(itertools.product(utility_range.round(ROUND_DECIMALS), tasks_range.round(ROUND_DECIMALS)),
                  key=lambda x: abs(x[0]) + abs(x[1]))

def process_scenario(qpq_system, scenario_key, debug=False):
    """Process a single scenario and return the results."""
    solution = qpq_system.optimize([0.80, 0.20])
    if solution.success:
        lambda1, lambda2 = solution.x
        return {
            "success": True,
            "lambda1": lambda1, "lambda2": lambda2,
            "objective": qpq_system.model.total_effort([lambda1, lambda2]),
            "effort1": qpq_system.model.effort_player1(lambda1, lambda2),
            "effort2": qpq_system.model.effort_player2(lambda1, lambda2),
            "tasks1": qpq_system.model.tasks_player1(lambda1, lambda2),
            "tasks2": qpq_system.model.tasks_player2(lambda1, lambda2)
        }
    return {"success": False}

def main():
    ensure_directory(SAVE_DIR)
    models = ["min", "max"]
    num_cluster_values = [(n1, n2) for n2 in range(1, 4) for n1 in range(1, n2 + 1)]
    
    for model in models:
        for num_cluster1, num_cluster2 in num_cluster_values:
            alpha_x, beta_x = (1, num_cluster1) if model == "min" else (num_cluster1, 1)
            alpha_y, beta_y = (1, num_cluster2) if model == "min" else (num_cluster2, 1)
            
            bidistribution = Bidistribution(alpha_x, beta_x, alpha_y, beta_y, copula_type="independent", theta=0)
            
            successful_scenarios = load_completed_scenarios(f"{SAVE_DIR}/success.csv", [])
            completed_scenarios = successful_scenarios | load_completed_scenarios(f"{SAVE_DIR}/failed.csv", [])
            
            min_util, max_util = (-0.2, 0.2)
            min_tasks, max_tasks = (-0.2, 0.2)
            if successful_scenarios:
                min_util, max_util = min(x[0] for x in successful_scenarios), max(x[0] for x in successful_scenarios)
                min_tasks, max_tasks = min(x[1] for x in successful_scenarios), max(x[1] for x in successful_scenarios)
            
            results, failed_results = [], []
            for utility_dev, tasks_dev in generate_scenarios():
                if (utility_dev, tasks_dev) in completed_scenarios:
                    continue
                
                if not is_within_useful_area(utility_dev, tasks_dev, min_util, max_util, min_tasks, max_tasks):
                    continue
                
                qpq_system = QPQOptimizationSystem(
                    model_type=model,
                    effort_constraint="percentage_of_others",
                    task_constraint="percentage_of_total",
                    bidistribution=bidistribution,
                    goal_utils=utility_dev,
                    goal_tasks=tasks_dev
                )
                
                result = process_scenario(qpq_system, (utility_dev, tasks_dev))
                if result["success"]:
                    results.append(result)
                else:
                    failed_results.append(result)
                
                update_rectangle(successful_scenarios, utility_dev, tasks_dev, result["success"])
            
            pd.DataFrame(results).to_csv(f"{SAVE_DIR}/success.csv", mode="a", index=False)
            pd.DataFrame(failed_results).to_csv(f"{SAVE_DIR}/failed.csv", mode="a", index=False)
            
if __name__ == "__main__":
    main()
