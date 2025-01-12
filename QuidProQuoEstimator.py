import numpy as np

from QuidProQuoBatch import QuidProQuoBatch

class QuidProQuoEstimator:
    def __init__(self, player_values, initial_lambdas, batch_size, w_array, q, goal_utils, goal_tasks,
                 learning_rate=0.01, tolerance=1e-5, max_iters=1000, optimizer='SGD', beta1=0.8, beta2=0.999):
        """
        Initializes the QuidProQuoEstimator class.

        Parameters:
        - player_values (np.array): Matrix of player values of shape (players, samples).
        - initial_lambdas (np.array): Initial lambda values to start the estimation process.
        - batch_size (int): Number of samples per batch for batch processing.
        - w_array (np.array): Array of weight factors for each restriction (size 2).
        - q (float): The order of the norm to use for penalization (should be > 0).
        - goal_utils (np.array): Target utilities for each player as a NumPy array.
        - goal_tasks (np.array): Target task counts for each player as a NumPy array.
        - learning_rate (float): Step size for updating lambdas in each iteration.
        - tolerance (float): Convergence tolerance for stopping the iterative process.
        - max_iters (int): Maximum number of iterations for convergence.
        - optimizer (str): The optimization algorithm to use ('SGD' or 'Adam').
        - beta1 (float): Exponential decay rate for the first moment estimate (for Adam).
        - beta2 (float): Exponential decay rate for the second moment estimate (for Adam).
        """
        # Initialize the QuidProQuoBatch instance
        self.qpq_instance = QuidProQuoBatch(player_values, initial_lambdas, batch_size, False)
        self.learning_rate = learning_rate
        self.tolerance = tolerance
        self.max_iters = max_iters
        self.current_lambdas = initial_lambdas.copy()
        self.n_players = player_values.shape[0]
        self.w_array = w_array  # Weight factors for utility and task penalties
        self.q = q  # Order of the norm for penalty calculation
        self.goal_utils = goal_utils  # Target utilities for each player
        self.goal_tasks = goal_tasks  # Target task counts for each player
        self.optimizer = optimizer  # Optimizer type ('SGD' or 'Adam')
        # Initialize Adam variables
        self.m = np.zeros_like(initial_lambdas)
        self.v = np.zeros_like(initial_lambdas)
        self.beta1 = beta1
        self.beta2 = beta2
        self.t = 0  # Time step for Adam

        self.debug = False

    def penalty_lq(self, current_utilities, current_task_counts, weight_factors, norm_order, target_utilities, target_task_counts):
        """
        Calculate the penalty based on the differences between current utilities and task counts
        versus target utilities and task counts using the L^q norm.

        Parameters:
        - current_utilities (np.array): Current utilities of the players as a NumPy array.
        - current_task_counts (np.array): Current task counts assigned to the players as a NumPy array.
        - weight_factors (np.array): Array of weight factors for penalties (size 2).
                                      weight_factors[0] for utility penalty, weight_factors[1] for task count penalty.
        - norm_order (float): The order of the norm to use for penalization (should be > 0).
        - target_utilities (np.array): Target utilities for each player as a NumPy array.
        - target_task_counts (np.array): Target task counts for each player as a NumPy array.

        Returns:
        - float: The total calculated penalty value.
        """
        # Validate the input parameter norm_order
        if norm_order <= 0:
            raise ValueError("The parameter norm_order must be greater than 0. A common choice is norm_order=2.")

        # Convert inputs to NumPy arrays for element-wise operations
        current_utilities = np.asarray(current_utilities)
        current_task_counts = np.asarray(current_task_counts)
        weight_factors = np.asarray(weight_factors)
        target_utilities = np.asarray(target_utilities)
        target_task_counts = np.asarray(target_task_counts)

        # Check that all input arrays have the same shape
        if not (current_utilities.shape == target_utilities.shape and current_task_counts.shape == target_task_counts.shape):
            raise ValueError("Input arrays must have the same shape.")

        # Validate the weight factors
        if len(weight_factors) != 2:
            raise ValueError("The length of weight_factors must be 2, corresponding to utility and task count penalties.")
        if not np.all(0.0 < weight_factors):
            raise ValueError("The weight factors must be positive values.")

        # Calculate the penalties for utilities and task counts using the L^q norm
        mean_utility_per_player = current_utilities/current_utilities.sum()
        utility_penalty = weight_factors[0] * np.power((mean_utility_per_player - target_utilities), norm_order)
        task_count_penalty = weight_factors[1] * np.power((current_task_counts - target_task_counts), norm_order)

        if self.debug:
            print("utility_penalty={utility_penalty}")
            print("task_count_penalty={task_count_penalty}")

        # Total penalty is the sum of the utility and task count penalties
        total_penalty = np.sum(utility_penalty) + np.sum(task_count_penalty)

        return total_penalty

    def _compute_penalty(self, utilities, assigned_tasks):
        """
        Computes the penalty for violating constraints using the penalty_lq function.

        Parameters:
        - utilities (np.array): Array of utilities for each player.
        - assigned_tasks (np.array): Array of tasks assigned to each player.

        Returns:
        - penalty (float): The total penalty based on constraint violations.
        """
        # Use penalty_lq to calculate the total penalty
        penalty = self.penalty_lq(utilities, assigned_tasks, self.w_array, self.q, self.goal_utils, self.goal_tasks)
        return penalty

    def _compute_gradient(self):
        """
        Computes the gradient of the cost function with respect to lambda parameters.

        Returns:
        - gradient (np.array): Gradient of the cost function with respect to lambdas.
        """
        current_lambdas = self.current_lambdas
        original_utility = self.qpq_instance.get_system_utility()  # Current utility with current lambdas
        original_utilities = self.qpq_instance.get_utilities()
        original_assigned_tasks = self.qpq_instance.get_task_distribution()
        original_penalty = self._compute_penalty(original_utilities, original_assigned_tasks)
        original_score = original_utility + original_penalty
        if self.debug:
            print("original_score", original_score)
            print(f"current_lambdas={current_lambdas}")

        gradient = np.zeros_like(self.current_lambdas)

        # Small perturbation for numerical gradient
        epsilon = 1e-4
        for i in range(1, self.n_players):
            for j in range(2):  # Two lambda components per player
                # Perturb lambda positively
                perturbed_lambdas_plus = current_lambdas.copy()
                perturbed_lambdas_plus[i, j] += epsilon
                self.qpq_instance.update_lambdas(perturbed_lambdas_plus)
                perturbed_utility_plus = self.qpq_instance.get_system_utility()
                utilities_plus = self.qpq_instance.get_utilities()
                assigned_tasks_plus = self.qpq_instance.get_task_distribution()
                penalty_plus = self._compute_penalty(utilities_plus, assigned_tasks_plus)
                score_plus = perturbed_utility_plus + penalty_plus
                if self.debug:
                    print(f"score_plus={score_plus} for player {i} and component {j}")
                    print(f"perturbed_lambdas_plus={perturbed_lambdas_plus}")

                # Perturb lambda negatively
                perturbed_lambdas_minus = current_lambdas.copy()
                perturbed_lambdas_minus[i, j] -= epsilon
                self.qpq_instance.update_lambdas(perturbed_lambdas_minus)
                perturbed_utility_minus = self.qpq_instance.get_system_utility()
                utilities_minus = self.qpq_instance.get_utilities()
                assigned_tasks_minus = self.qpq_instance.get_task_distribution()
                penalty_minus = self._compute_penalty(utilities_minus, assigned_tasks_minus)
                score_minus = perturbed_utility_minus + penalty_minus
                if self.debug:
                    print(f"score_minus={score_minus} for player {i} and component {j}")
                    print(f"perturbed_lambdas_minus={perturbed_lambdas_minus}")

                # Calculate numerical gradient using central difference
                gradient[i, j] = (score_plus - score_minus) / (2 * epsilon)

                # Reset lambdas in QuidProQuoBatch instance to original
                self.qpq_instance.update_lambdas(current_lambdas)

        return gradient, original_score
    
    def compute_constraints(self):
        original_utilities = self.qpq_instance.get_utilities()
        original_assigned_tasks = self.qpq_instance.get_task_distribution()
        return self._compute_constraints(original_utilities, original_assigned_tasks)
    
    def _compute_constraints(self, utilities, assigned_tasks):
        """
        Computes the constraints for the optimization problem, based on utility and task count violations.

        Parameters:
        - utilities (np.array): Array of current utilities for each player.
        - assigned_tasks (np.array): Array of current task counts assigned to each player.

        Returns:
        - constraints (np.array): The vector of constraint violations. Positive values indicate violations.
        """
        # Convert inputs to NumPy arrays for consistency
        utilities = np.asarray(utilities)
        assigned_tasks = np.asarray(assigned_tasks)

        # Ensure the shape matches targets
        if utilities.shape != self.goal_utils.shape or assigned_tasks.shape != self.goal_tasks.shape:
            raise ValueError("Shape mismatch: `utilities` and `assigned_tasks` must match the shape of `goal_utils` and `goal_tasks`.")

        # Compute the utility constraints: current utilities - target utilities
        utility_constraints = utilities / utilities.sum() - self.goal_utils

        # Compute the task count constraints: current task counts - target task counts
        task_constraints = assigned_tasks - self.goal_tasks

        # Combine constraints (e.g., stacking utility and task constraints into one vector)
        constraints = np.hstack((utility_constraints, task_constraints))

        if self.debug:
            print(f"Utility constraints: {utility_constraints}")
            print(f"Task constraints: {task_constraints}")
            print(f"Combined constraints: {constraints}")

        return constraints

    def estimate_lambdas(self):
        """
        Estimates the lambda parameters using stochastic approximation.

        Returns:
        - np.array: Estimated lambda values after convergence.
        """
        self.history_score = []  # List to track score history
        self.history_coefs = []  # List to track coefficient history
        
        for iteration in range(self.max_iters):
            # Reset batch iteration for fresh computation
            self.qpq_instance.reset_batches()

            # For Polyak–Ruppert averaging
            avg_lambdas = np.zeros_like(self.current_lambdas)
            accumulation_count = 0  # Counts iterations for averaging
            
            # Iterate over all batches
            batch_num = 0
            for batch_indices in self.qpq_instance:                
                # Compute gradient
                gradient, score = self._compute_gradient()
                if self.debug:
                    print(f"Score={score}, Gradient={gradient} for iteration={iteration} and batch={batch_num}")

                # Update lambdas based on selected optimizer
                if self.optimizer == 'SGD':
                    diff = self.learning_rate * gradient
                elif self.optimizer == 'Adam':
                    # gradient descent algorithm with adam
                    # https://machinelearningmastery.com/adam-optimization-from-scratch/
                    self.t += 1
                    self.m = self.beta1 * self.m + (1 - self.beta1) * gradient
                    self.v = self.beta2 * self.v + (1 - self.beta2) * (gradient ** 2)
                    m_hat = self.m / (1 - self.beta1 ** self.t)
                    v_hat = self.v / (1 - self.beta2 ** self.t)
                    diff = self.learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)
                batch_num += 1

                # Update current lambdas
                new_lambdas = self.current_lambdas - diff
                self.current_lambdas = new_lambdas
                self.qpq_instance.update_lambdas(self.current_lambdas)

                # Accumulate for averaging (Polyak–Ruppert averaging)
                avg_lambdas = ((avg_lambdas * accumulation_count) + self.current_lambdas) / (accumulation_count + 1)
                accumulation_count += 1

                # Store a copy to history
                self.history_score.append(score)
                self.history_coefs.append(new_lambdas.copy())

            print(f"avg_lambdas={avg_lambdas} for iteration={iteration}")
            diff = self.current_lambdas - avg_lambdas
            # Check for convergence
            # Checking if the absolute difference is small enough
            if np.all(np.abs(diff) <= self.tolerance):
                print(f"Converged after {iteration + 1} iterations.")
                break
            
            #if (accumulation_count % 20 == 0):
            self.current_lambdas = avg_lambdas
            self.qpq_instance.update_lambdas(self.current_lambdas)

            if (iteration % 5 == 0 or iteration == self.max_iters-1):
                print(f"Score={score}, Gradient={gradient}, lambdas={self.current_lambdas} for iteration={iteration}")

        return self.current_lambdas

    def get_estimated_lambdas(self):
        """Returns the estimated lambdas after running the estimation process."""
        return self.current_lambdas

    def get_estimated_normilazed_lambdas(self):
        """Returns the estimated lambdas after running the estimation process."""
        return self.qpq_instance.normalize_lambdas()