import numpy as np
from OptimizationSystem import OptimizationSystem
from QuidProQuo import QuidProQuo

class QPQSystem(OptimizationSystem):
    def __init__(self, player_values, goal_utils, goal_taks):
        """
        Generic Optimization System.

        Parameters:
        - player_values (np.array): Matrix of player values of shape (players, samples).
        """
        self.constraints = [self.evaluate_assigned_tasks, self.evaluate_assigned_effort]
        self.n_players = player_values.shape[0]
        self.qpq = QuidProQuo(player_values)

    def evaluate_objective(self, x):
        """
        Evaluate the objective function at a given point (could have noise).

        Parameters:
        x (list or ndarray): The point at which to evaluate the objective function.

        Returns:
        float: The value of the objective function.
        """
        self.qpq.update_lambdas([[1,0], x])
        return self.qpq.get_system_utility()

    def evaluate_assigned_tasks(self, x):
        self.qpq.update_lambdas([[1,0], x])
        return 0

    def evaluate_assigned_effort(self, x):
        self.qpq.update_lambdas([[1,0], x])
        return 0