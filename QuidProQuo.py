import numpy as np

class QuidProQuo:
    def __init__(self, player_values, lambdas, policy = "min", debug = False):
        """
        Initializes the QuidProQuo class with player values and transformation coefficients.

        Parameters:
        - player_values (np.array): Matrix of player values of shape (players, samples).
        - lambdas (np.array): Matrix of coefficients for linear transformations for each player.
        """
        self.player_values = player_values
        self.lambdas = lambdas
        self.n_players = player_values.shape[0]
        self.n_samples = player_values.shape[1]
        self._reset_calculation()
        self.debug = debug
        self.policy = policy

        # Validate that all λ_j,0 are positive
        if not np.all(self.lambdas[:, 0] > 0):
            raise ValueError("All λ_j,0 values must be positive and non-zero.")

    def _psitransform(self, a, player):
        """Applies a linear transformation to a value for a given player."""
        return self.lambdas[player][0] * a + self.lambdas[player][1]

    def _apply_transform(self):
        """Applies linear transformations to the player values."""
        transformed_values = np.zeros_like(self.player_values)
        for index in range(self.n_players):
            transformed_values[index] = [self._psitransform(value, index) for value in self.player_values[index]]
        return transformed_values

    def _calculate_winners(self, transformed_values):
        """Determines the winning players for each round."""
        if self.policy == "min":
            return np.argmin(transformed_values, axis=0, keepdims=True).flatten()
        else:
            return np.argmax(transformed_values, axis=0, keepdims=True).flatten()

    def _calculate_utilities(self, winners):
        """Calculates total utility for each player based on their wins."""
        for k in range(self.n_samples):
            if self.policy == "min":
                for j in range(len(self.player_values)):
                    # Only add to the players who are not the winners for that k round.
                    if j != winners[k]:
                        self.utilities[j] += self.player_values[j][k]
            else: # max
                self.utilities[winners[k]] += self.player_values[winners[k]][k]
        self.utilities = self.utilities / self.n_samples
        return self.utilities

    def _calculate_assigned_tasks(self, winners):
        """Calculates the number of tasks assigned to each player."""
        for k in range(self.n_samples):
            self.assigned_tasks[winners[k]] += 1  # Increment task count for the winning player
        self.assigned_tasks = self.assigned_tasks / self.n_samples
        return self.assigned_tasks
    
    def _reset_calculation(self):
        # Reset the calculated values
        self.utilities = np.zeros(self.n_players)
        self.assigned_tasks = np.zeros(self.n_players)  # New attribute for assigned tasks
        self.calculated = False  # Flag to check if calculations have been performed

    def get_system_utility(self):
        """Calculates and returns the system utility (average of winning values)."""
        if self.calculated:
            return self.final_utility  # Return the previously calculated utility

        transformed_values = self._apply_transform()
        winners = self._calculate_winners(transformed_values)
        self._calculate_utilities(winners)
        self._calculate_assigned_tasks(winners)  # Update assigned tasks

        if (self.debug):
            print("Players values: ", self.player_values)
            print("Transformed values: ", transformed_values)
            print("Winners: ", winners)
            print("% of assigned Tasks: ", self.assigned_tasks)
            print("Utilities: ", self.utilities)

        self.final_utility = np.sum(self.utilities)
        self.calculated = True  # Mark calculations as performed
        return self.final_utility

    def update_lambdas(self, new_lambdas):
        """Updates the transformation coefficients and resets calculations."""
        self.lambdas = new_lambdas
        if (self.lambdas[0] < 0):
            self.lambdas[0] = 0
        self._reset_calculation() # Reset the calculated values

    def get_task_distribution(self):
        """Returns the distribution of tasks per player or raises an error if not calculated."""
        if not self.calculated:
            self.get_system_utility()
        return self.assigned_tasks

    def get_utilities(self):
        """Returns the calculated utilities for each player or raises an error if not calculated."""
        if not self.calculated:
            self.get_system_utility()
        return self.utilities

    def normalize_lambdas(self, player_index=0):
        """
        Normalizes the lambdas for a specific player (default is player 0).

        Parameters:
        - player_index (int): Index of the player for whom to normalize the lambdas (default is 0).

        Returns:
        - np.array: Normalized lambdas for all players based on the specified player's lambdas.
        """
        if player_index < 0 or player_index >= self.n_players:
            raise ValueError("Invalid player index.")

        lambda_0 = self.lambdas[player_index][0]  # λ_0,0
        lambda_1 = self.lambdas[player_index][1]  # λ_0,1

        if lambda_0 <= 0:
            raise ValueError("λ_player,0 must be positive and non-zero for normalization.")

        normalized_lambdas = np.zeros_like(self.lambdas)
        for i in range(self.n_players):
            normalized_lambdas[i][0] = self.lambdas[i][0] / lambda_0               # Normalizing λ_player,0
            normalized_lambdas[i][1] = (self.lambdas[i][1] - lambda_1) / lambda_0  # Normalizing λ_player,1

        return normalized_lambdas