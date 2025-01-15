import numpy as np
from OptimizationSystem import OptimizationSystem
from QuidProQuo import QuidProQuo

class QPQSystem(OptimizationSystem):
    def __init__(self, player_values, goal_utils, goal_taks, step_size=1e-4):
        """
        Generic Optimization System.

        Parameters:
        - player_values (np.array): Matrix of player values of shape (players, samples).
        """
        super().__init__(step_size)
        #self.constraints = [self.evaluate_assigned_tasks, self.evaluate_assigned_effort]
        self.constraints = [self.evaluate_assigned_tasks, self.evaluate_assigned_effort]
        self.constraint_labels = ["Assigned tasks", "Assigned effort"]
        self.n_players = player_values.shape[0]
        self.qpq = QuidProQuo(player_values)
        self.goal_utils = goal_utils
        self.goal_taks = goal_taks

    def evaluate_objective(self, x):
        """
        Evaluate the objective function at a given point (could have noise).

        Parameters:
        x (list or ndarray): The point at which to evaluate the objective function.

        Returns:
        float: The value of the objective function.
        """
        self.qpq.update_lambdas(self.generate_lambdas(x))
        return self.qpq.get_system_utility()

    def evaluate_assigned_tasks(self, x):
        self.qpq.update_lambdas(self.generate_lambdas(x))
        current_tasks_counts = self.qpq.get_task_distribution()
        task_count_penalty = np.abs(current_tasks_counts - self.goal_taks)
        return np.sum(task_count_penalty)

    def evaluate_assigned_effort(self, x):
        self.qpq.update_lambdas(self.generate_lambdas(x))
        current_utilities = self.qpq.get_utilities()
        mean_utility_per_player = current_utilities/current_utilities.sum()
        utility_penalty = np.abs(mean_utility_per_player - self.goal_utils)
        return np.sum(utility_penalty)
    
    def generate_lambdas(self, x):
        rst = x
        if (isinstance(x, np.ndarray)):
            rst = x.tolist()

        if (rst[0] < 0):
            rst[0] = 0

        return [[1,0], rst]