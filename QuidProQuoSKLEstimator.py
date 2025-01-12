import numpy as np
from sklearn.base import BaseEstimator
from QuidProQuoBatch import QuidProQuoBatch

class QuidProQuoSKLEstimator(BaseEstimator):
    def __init__(self, initial_lambdas =None, batch_size=None, w_array=None, q=None, goal_utils=None, goal_tasks=None,
                 learning_rate=0.01, decay_rate=0.05, tolerance=1e-5, max_iters=1000, optimizer='SGD', beta1=0.8, beta2=0.999, initial_rho=1.0):
        """
        Initializes the QuidProQuoSKLEstimator class.
        Estimator using a stochastic optimization algorithm with Polyak–Ruppert averaging for lambda parameters in a QPQ Game.

        Parameters:
        - initial_lambdas (np.array): Initial lambda values to start the estimation process.
        - batch_size (int): Number of samples per batch for batch processing.
        - w_array (np.array): Array of weight factors for each restriction (size 2).
        - q (float): The order of the norm to use for penalization (should be > 0).
        - goal_utils (np.array): Target utilities for each player as a NumPy array.
        - goal_tasks (np.array): Target task counts for each player as a NumPy array.
        - learning_rate (float): Step size for updating lambdas in each iteration.
        - decay_rate (float): .
        - tolerance (float): Convergence tolerance for stopping the iterative process.
        - max_iters (int): Maximum number of iterations for convergence.
        - optimizer (str): The optimization algorithm to use ('SGD' or 'Adam').
        - beta1 (float): Exponential decay rate for the first moment estimate (for Adam).
        - beta2 (float): Exponential decay rate for the second moment estimate (for Adam).
        """
        self.initial_lambdas = initial_lambdas
        self.batch_size = batch_size
        self.w_array = w_array
        self.q = q
        self.goal_utils = goal_utils
        self.goal_tasks = goal_tasks
        self.learning_rate = learning_rate
        self.tolerance = tolerance
        self.constraint_tolerance = 1e-4 
        self.max_iters = max_iters
        self.optimizer = optimizer

        # Initialize Adam variables
        self.beta1 = beta1
        self.beta2 = beta2

        self.initial_rho = initial_rho
        self.rho_increase_factor = 1.005

        self.debug = False
        self.decay_rate = decay_rate

    def set_params(self, **params):
        """
        Set the parameters for the estimator. This method is compatible with GridSearchCV.
        """
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def get_params(self, deep=True):
        """
        Get the parameters for the estimator. This method is compatible with GridSearchCV.
        """
        return {
            'initial_lambdas': self.initial_lambdas,
            'batch_size': self.batch_size,
            'learning_rate': self.learning_rate,
            'decay_rate': self.decay_rate,
            'tolerance': self.tolerance,
            'max_iters': self.max_iters,
            'optimizer': self.optimizer,
            'beta1': self.beta1,
            'beta2': self.beta2,
            'initial_rho': self.initial_rho,
            'w_array': self.w_array,
            'q': self.q,
            'goal_utils': self.goal_utils,
            'goal_tasks': self.goal_tasks
        }
        
    def fit(self, X, y=None):
        """
        Fits the model using the provided player values matrix `X`
        Supports multiple optimization methods via `self.optimizer`, including:
            - ALM: Augmented Lagrangian Method.
            - SGD: Stochastic Gradient Descent.
            - Adam: Adam optimizer.

        Parameters:
        - X (np.array): Matrix of player values of shape (samples, players).
        - y (ignored): Not used, exists for compatibility with sklearn API.
        """
        # Initialize the QuidProQuoBatch instance using X and initial lambdas
        self.qpq_instance = QuidProQuoBatch(X, self.initial_lambdas, self.batch_size, False)
        self.current_lambdas = self.initial_lambdas.copy()
        self.n_players = self.qpq_instance.player_values.shape[0]
        
        # Initialize variables based on optimizer
        if self.optimizer == "ALM":
            self.mu = np.zeros_like(self.current_lambdas)  # Lagrange multipliers
            self.rho = self.initial_rho                    # Penalty parameter
        elif self.optimizer == "Adam":
            # General optimization variables for Adam
            self.m = np.zeros_like(self.initial_lambdas)  # For Adam
            self.v = np.zeros_like(self.initial_lambdas)  # For Adam
            self.t = 0  # Time step for Adam

        self.history_score = []  # Track score history
        self.history_coefs = []  # Track coefficient history
        self.history_constraints= []  # Track constraints history

        include_penalty = self.optimizer in ["SGD", "Adam"]

        for iteration in range(self.max_iters):
            # Reset batch iteration
            self.qpq_instance.reset_batches()
            avg_lambdas = np.zeros_like(self.current_lambdas)
            accumulation_count = 0

            # Update learning rate dynamically for SGD/ALM
            if self.optimizer in ["SGD", "ALM"]:
                current_learning_rate = self.learning_rate / (1 + self.decay_rate * iteration)


            # Iterate over all batches
            for batch_indices in self.qpq_instance:
                # Compute gradient and score with or without penalty   
                gradient, score = self._compute_gradient(include_penalty=include_penalty)
                
                if self.debug:
                    if self.optimizer == "ALM":
                        print(f"Iteration={iteration}, Score={score}, Constraints={constraints}, Lambdas={self.current_lambdas}")
                    else:
                        print(f"Iteration={iteration}, Score={score}, Lambdas={self.current_lambdas}")

                # Update lambdas based on selected optimizer
                if self.optimizer == 'SGD':
                    diff = current_learning_rate * gradient
                elif self.optimizer == 'Adam':
                    # Gradient descent algorithm with Adam
                    self.t += 1
                    self.m = self.beta1 * self.m + (1 - self.beta1) * gradient
                    self.v = self.beta2 * self.v + (1 - self.beta2) * (gradient ** 2)
                    m_hat = self.m / (1 - self.beta1 ** self.t)
                    v_hat = self.v / (1 - self.beta2 ** self.t)
                    diff = self.learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)
                elif self.optimizer == "ALM":
                    # ALM specific update: Lagrange multipliers and penalty handling
                    constraints = self.compute_constraints()
                    #print("gradient.shape=",gradient.shape)
                    #print("self.mu.shape=",self.mu.shape)
                    #print("self.rho=",self.rho)
                    #print("constraints.shape=",constraints.shape)
                    lagrangian_gradient = gradient + self.mu + self.rho * constraints
                    diff = current_learning_rate * lagrangian_gradient

                    # If using ALM, update Lagrange multipliers
                    self.mu += self.rho * constraints
                    
                    # Adjust the penalty parameter if using ALM
                    if np.linalg.norm(constraints) > self.constraint_tolerance:
                        self.rho *= self.rho_increase_factor

                # Update lambdas and accumulate for averaging
                self.current_lambdas += diff
                self.qpq_instance.update_lambdas(self.current_lambdas)
                    
                
                # Accumulate for averaging (Polyak–Ruppert averaging)
                avg_lambdas = ((avg_lambdas * accumulation_count) + self.current_lambdas) / (accumulation_count + 1)
                accumulation_count += 1

                # Store a copy to history
                self.history_score.append(score)
                self.history_coefs.append(self.current_lambdas.copy())
                if self.optimizer == "ALM":
                    self.history_constraints.append(constraints.copy())

            # print(f"avg_lambdas={avg_lambdas} for iteration={iteration}")
            # Check for convergence
            if np.all(np.abs(diff) <= self.tolerance):
                print(f"Converged after {iteration + 1} iterations.")
                break

            self.current_lambdas = avg_lambdas
            self.qpq_instance.update_lambdas(self.current_lambdas)

            if (iteration % 5 == 0 or iteration == self.max_iters-1):
                print(f"Score={score}, Gradient={gradient}, lambdas={self.current_lambdas} for iteration={iteration}")

        return self
    
    def predict(self, X):
        """
        Predict method to comply with scikit-learn API. Since this is an estimator, it simply returns the lambdas.

        Parameters:
        - X: Feature matrix (ignored in this implementation).
        """
        return self.current_lambdas

    def score(self, X, y=None):
        """
        Custom scoring method for QuidProQuoSKLEstimator.
        Computes a score based on the task distribution accuracy or utility achieved 
        for each player. The score should be consistent with the QuidProQuo algorithm's objectives.

        Parameters
        ----------
            Parameters:
            - X (np.array): Matrix of player values of shape (samples, players).
            - y (ignored): Not used, exists for compatibility with sklearn API.
            True labels or performance targets to compare against. Not used in this
            specific QuidProQuo implementation, but may be needed for compatibility with
            scikit-learn's GridSearchCV.

        Returns
        -------
        float
            A numeric score indicating the algorithm's performance. Higher values
            represent better performance.
        """
        # Assuming X holds the player data for which we calculate the utility score
        # or task distribution accuracy based on QuidProQuo's calculations.

        qpq_tmp_instance = QuidProQuoBatch(X.T, self.initial_lambdas, self.batch_size, False)
        
        # Calculate utility based on new values
        tmp_utility = qpq_tmp_instance.get_system_utility()  # Current utility with current lambdas
        tmp_utilities = qpq_tmp_instance.get_utilities()
        tmp_assigned_tasks = qpq_tmp_instance.get_task_distribution()
        tmp_penalty = self._compute_penalty(tmp_utilities, tmp_assigned_tasks)
        tmp_score = tmp_utility + tmp_penalty

        # Higher values represent better performance.
        return 1 - tmp_score

    def _penalty_lq(self, current_utilities, current_task_counts, weight_factors, norm_order, target_utilities, target_task_counts):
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
        # Use _penalty_lq to calculate the total penalty
        penalty = self._penalty_lq(utilities, assigned_tasks, self.w_array, self.q, self.goal_utils, self.goal_tasks)
        return - penalty

    def _compute_gradient(self, include_penalty=True):
        """
        Computes the gradient of the cost function with respect to lambda parameters.

        Parameters:
        - include_penalty (bool): If True, includes penalties in the gradient calculation; 
                                otherwise, only considers the base system utility.

        Returns:
        - gradient (np.array): Gradient of the cost function with respect to lambdas.
        - original_score (float): Original cost (utility + penalty, if applicable).
        """

        def compute_score_with_lambdas(lambdas):
            """Helper function to compute score given a lambda configuration."""
            self.qpq_instance.update_lambdas(lambdas)
            perturbed_utility = self.qpq_instance.get_system_utility()
            if include_penalty:
                perturbed_utilities = self.qpq_instance.get_utilities()
                perturbed_tasks = self.qpq_instance.get_task_distribution()
                perturbed_penalty = self._compute_penalty(perturbed_utilities, perturbed_tasks)
            else:
                perturbed_penalty = 0.0
            return perturbed_utility + perturbed_penalty
        
        current_lambdas = self.current_lambdas

        # Compute the original score using current lambdas
        original_score = compute_score_with_lambdas(current_lambdas)
        if self.debug:
            print("original_score:", original_score)
            print("current_lambdas:", current_lambdas)

        # Initialize gradient array
        gradient = np.zeros_like(current_lambdas)

        # Small perturbation for numerical gradient
        epsilon = 1e-4

        # Calculate numerical gradient using central differences
        for i in range(1, self.n_players):
            for j in range(2):  # Two lambda components per player
                # Perturb lambda positively
                lambdas_plus = current_lambdas.copy()
                lambdas_plus[i, j] += epsilon
                score_plus = compute_score_with_lambdas(lambdas_plus)
                if self.debug:
                    print(f"score_plus={score_plus} for player {i} and component {j}")

                # Perturb lambda negatively
                lambdas_minus = current_lambdas.copy()
                lambdas_minus[i, j] -= epsilon
                score_minus = compute_score_with_lambdas(lambdas_minus)
                if self.debug:
                    print(f"score_minus={score_minus} for player {i} and component {j}")

                # Central difference approximation
                gradient[i, j] = (score_plus - score_minus) / (2 * epsilon)

        # Reset lambdas to original state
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
        if utilities.shape != np.asarray(self.goal_utils).shape or assigned_tasks.shape != np.asarray(self.goal_tasks).shape:
            raise ValueError("Shape mismatch: `utilities` and `assigned_tasks` must match the shape of `goal_utils` and `goal_tasks`.")

        # Compute the utility constraints: current utilities - target utilities
        utility_constraints = utilities / utilities.sum() - self.goal_utils

        # Compute the task count constraints: current task counts - target task counts
        task_constraints = assigned_tasks - self.goal_tasks

        # Combine constraints (e.g., stacking utility and task constraints into one vector)
        constraints = np.hstack((utility_constraints, task_constraints)).reshape((2,2))

        if self.debug:
            print(f"Utility constraints: {utility_constraints}")
            print(f"Task constraints: {task_constraints}")
            print(f"Combined constraints: {constraints}")

        return constraints

    def get_estimated_lambdas(self):
        return self.current_lambdas

    def get_estimated_normalized_lambdas(self):
        return self.qpq_instance.normalize_lambdas()

    def get_history_coefs(self):
        return self.history_coefs