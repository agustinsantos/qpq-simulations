import numpy as np

from QuidProQuo import QuidProQuo

class QuidProQuoBatch(QuidProQuo):
    def __init__(self, player_values, lambdas, batch_size, debug=False):
        """
        Initializes the QuidProQuoBatch class, inheriting from QuidProQuo.

        Parameters:
        - player_values (np.array): Matrix of player values of shape (players, samples).
        - lambdas (np.array): Matrix of coefficients for linear transformations for each player.
        - batch_size (int): Number of samples per batch.
        - debug (bool): Enables debug mode for verbose output. Default is False.

        Raises:
        - ValueError: If batch_size is not an exact divisor of the number of samples.
        """
        super().__init__(player_values, lambdas, debug)
        self.batch_size = batch_size
        # Check that batch_size is an exact divisor of the total number of samples
        if self.n_samples % self.batch_size != 0:
            raise ValueError(f"batch_size ({self.batch_size}) must be an exact divisor of the number of samples ({self.n_samples}).")

        self.batch_indices = None
        self.current_indices = None
        self._generate_batches()

    def _generate_batches(self):
        """Generates a new random sequence of batches."""
        indices = np.arange(self.n_samples)
        np.random.shuffle(indices)
        self.batch_indices = np.array_split(indices, np.ceil(self.n_samples / self.batch_size).astype(int))
        if (self.debug):
            print("Batch indices at _generate_batches: ", self.batch_indices)
        self.reset_batch_iteration()

    def next_batch(self):
        """
        Moves to the next batch, or wraps around if at the end.

        Returns:
        - (np.array): The indices for the current batch of samples.
        """
        if (self.current_batch >= len(self.batch_indices)):
            self.current_batch = 0  # Wrap around to the first batch
        self.current_indices = self.batch_indices[self.current_batch]
        self.current_batch += 1
        self._reset_calculation()
        if (self.debug):
            print("Current_batch at next_batch: ", self.current_batch)
        return self.current_indices

    def total_batches(self):
        """Returns the total number of batches."""
        return len(self.batch_indices)

    def reset_batch_iteration(self):
        """Resets the batch index for iteration, starting from the first batch."""
        self.current_batch = 0
        self.current_indices = self.batch_indices[self.current_batch]
        self._reset_calculation()

    def __iter__(self):
        """Initializes iteration over batches."""
        self.reset_batch_iteration()
        if (self.debug):
            print("Current_batch at __iter__: ", self.current_batch)
        return self

    def __next__(self):
        """
        Returns the next batch in the sequence for iteration, or stops if at the end.

        Returns:
        - (np.array): The indices for the current batch of samples.

        Raises:
        - StopIteration: If there are no more batches to iterate over.
        """
        if (self.debug):
            print("Current_batch at __next__: ", self.current_batch)
        if self.current_batch < len(self.batch_indices):
            self.next_batch()
            return self.current_indices
        else:
            self.reset_batch_iteration()  # Optional: Reset for next iteration
            raise StopIteration

    def _apply_batch_transform(self, batch_indices):
        """Applies linear transformations only to the values in the current batch."""
        transformed_values = np.zeros((self.n_players, len(batch_indices)))
        for index in range(self.n_players):
            transformed_values[index] = [
                self._psitransform(self.player_values[index][i], index) for i in batch_indices
            ]
        return transformed_values

    def _calculate_batch_utilities(self, winners, batch_indices):
        """Calculates total utility for each player based on their wins within the batch."""
        batch_utility = np.zeros(self.n_players)
        for k, winner in enumerate(winners):
            batch_utility[winner] += self.player_values[winner][batch_indices[k]]
        self.utilities = batch_utility / len(batch_indices)  # Normalize by batch size
        return self.utilities

    def _calculate_batch_assigned_tasks(self, winners, batch_indices):
        """Calculates the number of tasks assigned to each player within the batch."""
        batch_tasks = np.zeros(self.n_players)
        for winner in winners:
            batch_tasks[winner] += 1  # Increment task count for the winning player
        self.assigned_tasks = batch_tasks / len(batch_indices)  # Normalize by batch size
        return self.assigned_tasks

    def get_system_utility(self):
        """
        Calculates and returns the system utility (average of winning values) for the current batch.

        Returns:
        - (float): Total system utility for the current batch.
        """
        if self.calculated:
            return self.final_utility  # Return the previously calculated utility

        if (self.debug):
            print("Batch current indices: ", self.current_indices)
            print("Next batch: ", self.current_batch)
            print("Calculated: ", self.calculated)

        batch_player_values = self.player_values[:, self.current_indices]

        # Apply transform only to batch values
        transformed_values = self._apply_batch_transform(self.current_indices)
        winners = self._calculate_winners(transformed_values)
        self._calculate_batch_utilities(winners, self.current_indices)
        self._calculate_batch_assigned_tasks(winners, self.current_indices)  # Update assigned tasks

        if (self.debug):
            print("Players values: ", batch_player_values)
            print("Transformed values: ", transformed_values)
            print("Winners: ", winners)
            print("% of assigned Tasks: ", self.assigned_tasks)
            print("Utilities: ", self.utilities)

        self.final_utility = np.sum(self.utilities)
        self.calculated = True  # Mark calculations as performed
        return self.final_utility

    def reset_batches(self):
        """Resets and regenerates the batch order."""
        self._generate_batches()