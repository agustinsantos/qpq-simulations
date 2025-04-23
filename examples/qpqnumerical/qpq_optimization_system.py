from scipy.optimize import minimize
from qpq_models import QPQModelMin
from qpq_models import QPQModelMax
from bivariate_distribution import Bidistribution

class QPQOptimizationSystem:
    """Class to define and solve the optimization system."""

    def __init__(self, model_type: str, bidistribution: Bidistribution, 
                 effort_constraint: str, task_constraint: str,
                 goal_utils: float, goal_tasks: float):
        """
        Initialize the optimization system.
        
        :param model_type: Type of QPQ model ('min' or 'max').
        :param bidistribution: An instance of the Bidistribution class.
        :param effort_constraint: Effort constraint type ('percentage_of_others' or 'percentage_of_total').
        :param task_constraint: Task constraint type ('percentage_of_others' or 'percentage_of_total').
        :param goal_utils: The goal value for the effort constraint.
        :param goal_tasks: The goal value for the task constraint.
        """
        # Select the optimization model based on user input
        if model_type == "min":
            self.model = QPQModelMin(bidistribution)
        elif model_type == "max":
            self.model = QPQModelMax(bidistribution)
        else:
            raise ValueError("Invalid model type. Choose 'min' or 'max'.")
        
        # Select the effort and task constraint types
        # The constraints define whether the percentage is calculated with respect to other players or to the total system
        if effort_constraint not in ["percentage_of_others", "percentage_of_total"]:
            raise ValueError("Invalid effort constraint. Choose 'percentage_of_others' or 'percentage_of_total'.")
        if task_constraint not in ["percentage_of_others", "percentage_of_total"]:
            raise ValueError("Invalid task constraint. Choose 'percentage_of_others' or 'percentage_of_total'.")
        
        self.effort_constraint = effort_constraint
        self.task_constraint = task_constraint

        # Select the constraint functions based on the effort and task constraints
        if self.effort_constraint == "percentage_of_total":
            self.effort_constraint_func = self.constraint_effort_integral_percentage_of_total
        else:
            self.effort_constraint_func = self.constraint_effort_integral_percentage_of_others

        if self.task_constraint == "percentage_of_total":
            self.task_constraint_func = self.constrained_tasks_integral_percentage_of_total
        else:
            self.task_constraint_func = self.constrained_tasks_integral_percentage_of_others

        self.goal_utils = goal_utils
        self.goal_tasks = goal_tasks

    @staticmethod
    def get_optimal_goals(model_type: str, 
                          effort_constraint: str, task_constraint: str,
                          num_cluster1=1, num_cluster2=1):
        """Return the optimal goals for two clusters with size num_cluster1 and num_cluster2 ."""
        # Relationship between them:
        #   percent_of_other = percent_of_total / (1 - percent_of_total)
        #   percent_of_total = percent_of_other / (1 + percent_of_other)

        if (model_type == "min"):
            if effort_constraint == "percentage_of_others":
                goal_utils = num_cluster1/num_cluster2                      # OK
            else: # effort_constraint == percentage_of_total
                goal_utils = num_cluster1/(num_cluster1 + num_cluster2)     # OK

            if task_constraint == "percentage_of_others":
                goal_tasks = num_cluster1/num_cluster2                      # OK
            else: # task_constraint == percentage_of_total
                goal_tasks = num_cluster1/(num_cluster1 + num_cluster2)     # OK
        else:
            if effort_constraint == "percentage_of_others":
                goal_utils = num_cluster1/num_cluster2
            else: # effort_constraint == percentage_of_total
                goal_utils = (num_cluster1)/(num_cluster1 + num_cluster2) # TODO: Check this value

            if task_constraint == "percentage_of_others":
                goal_tasks = num_cluster1/num_cluster2 
            else: # task_constraint == percentage_of_total
                goal_tasks = (num_cluster1)/(num_cluster1 + num_cluster2)
                
        return goal_utils, goal_tasks
    
    def constrained_tasks_integral_percentage_of_total(self, params):
        """Handle the task constraint where the percentage is calculated with respect to the total system."""
        lambda1, lambda2 = params  # Parameters to optimize
        left_integral = self.model.tasks_player1(lambda1, lambda2)
        return (left_integral - self.goal_tasks)**2

    def constrained_tasks_integral_percentage_of_others(self, params):
        """Handle the task constraint where the percentage is calculated with respect to other players."""
        lambda1, lambda2 = params  # Parameters to optimize
        left_integral = self.model.tasks_player1(lambda1, lambda2)
        right_integral = self.model.tasks_player2(lambda1, lambda2)
        
        # Avoid division by zero
        if (abs(right_integral) <= 1e-8):
            return 1e+18
        
        return (left_integral/right_integral - self.goal_tasks)**2

    def constraint_effort_integral_percentage_of_total(self, params):
        """Handle the effort constraint where the percentage is calculated with respect to the total system."""
        lambda1, lambda2 = params  # Parameters to optimize
        # Calculate both integrals
        left_integral = self.model.effort_player1(lambda1, lambda2)
        right_integral = self.model.effort_player2(lambda1, lambda2)
        
        # Avoid division by zero
        if (abs(left_integral + right_integral) <= 1e-8):
            return 1e+18
        
        ratio = left_integral / (left_integral + right_integral)
        return (ratio - self.goal_utils)**2  # Must be equal to goal_utils
    
    def constraint_effort_integral_percentage_of_others(self, params):
        """Handle the effort constraint where the percentage is calculated with respect to other players."""
        lambda1, lambda2 = params  # Parameters to optimize
        # Calculate both integrals
        left_integral = self.model.effort_player1(lambda1, lambda2)
        right_integral = self.model.effort_player2(lambda1, lambda2)
        
        # Avoid division by zero
        if (abs(right_integral) <= 1e-8):
            return 1e+18
        
        ratio = left_integral / right_integral
        return (ratio - self.goal_utils)**2  # Must be equal to goal_utils
    
    def total_effort(self, params):
        return self.model.total_effort(params)
    
    def optimize(self, initial_guess):
        """
        Optimize the system based on the selected model and constraints.
        
        :param initial_guess: Initial values for lambda1 and lambda2.
        :return: The optimization result.
        """
        # Set the constraints for optimization
        constraints = [
            {'type':'eq', 'fun': self.task_constraint_func},
            {'type':'eq', 'fun': self.effort_constraint_func}
        ]

        # Define a function to return the negative of total_effort
        def negative_total_effort(lambdas):
            return -1 * self.model.total_effort(lambdas)
        
        if isinstance(self.model, QPQModelMin):
            result = minimize(self.model.total_effort, initial_guess, constraints=constraints, tol=1e-12,
                            method='SLSQP', options={'ftol':1e-8, 'disp':True})
        else:
            result = minimize(negative_total_effort, initial_guess, constraints=constraints, tol=1e-12,
                            method='SLSQP', options={'ftol':1e-8, 'disp':True})
        
        return result
