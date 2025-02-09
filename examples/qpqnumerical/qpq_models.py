from abc import ABC, abstractmethod
from collections import OrderedDict
from scipy.integrate import dblquad
from bivariate_distribution import Bidistribution

class QPQModelBase(ABC):
    """Abstract base class for QPQ models, defining common methods."""

    def __init__(self, bidistribution: Bidistribution, cache_size: int = 100):
        """
        Initialize with an instance of Bidistribution to use its density function and set up a cache.
        
        :param bidistribution: Instance of the Bidistribution class.
        :param cache_size: Maximum number of items allowed in the cache.
        """
        self.model = "N/A"
        self.pi = bidistribution.pi
        # Cache for previously computed integrals, using an OrderedDict for efficient eviction of old values
        self._cache = OrderedDict()
        self.cache_size = cache_size  # Set the maximum size of the cache
    
    @staticmethod
    def tasks1(theta1, theta2):
        """Return the number of tasks of player 1."""
        return 1

    @staticmethod
    def tasks2(theta1, theta2):
        """Return the number of tasks of player 2."""
        return 1

    @staticmethod
    def effort1(theta1, theta2):
        """Return the effort associated with player 1."""
        return theta1

    @staticmethod
    def effort2(theta1, theta2):
        """Return the effort associated with player 2."""
        return theta2

    @abstractmethod
    def _integral_effort1(self, lambda1, lambda2):
        """Compute the effort of the player 1 (must be implemented in subclasses)."""
        pass

    @abstractmethod
    def _integral_effort2(self, lambda1, lambda2):
        """Compute the effort of the player 2 (must be implemented in subclasses)"""
        pass

    @abstractmethod
    def _integral_tasks1(self, lambda1, lambda2):
        """Compute the porcentage of tasks for player 1 (must be implemented in subclasses)"""
        pass

    def _integral_tasks2(self, lambda1, lambda2):
        """Compute the porcentage of tasks for player 2"""
        return 1 - self.integral_tasks1(lambda1, lambda2)

    def _get_from_cache(self, lambda1, lambda2, func):
        """
        Retrieve the integral result from cache, or compute it if not cached.
        If the cache exceeds its limit, remove the least recently used item.

        :param lambda1: First parameter for the integral.
        :param lambda2: Second parameter for the integral.
        :param func: The integral function to be executed if not cached.
        :return: Cached or newly computed integral result.
        """
        key = (lambda1, lambda2, func.__name__)
        # Check if the result is already in cache
        if key in self._cache:
            # Move the accessed item to the end (indicating recent usage)
            self._cache.move_to_end(key)
            #print(f"Using cached value for {func.__name__} with lambda1={lambda1:.4f}, lambda2={lambda2:.4f}")
            return self._cache[key]
        else:
            # Compute the integral if not cached
            result = func(lambda1, lambda2)
            # Add the new result to the cache
            self._cache[key] = result
            # If the cache exceeds the max size, remove the oldest item
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)  # Pop the oldest item (LRU)
            return result

    def effort_player1(self, lambda1, lambda2):
        """Compute the effort of the player 1"""
        # Use cached integrals if possible
        integral1 = self._get_from_cache(lambda1, lambda2, self._integral_effort1)
        return integral1

    def effort_player2(self, lambda1, lambda2):
        """Compute the effort of the player 2 (must be implemented in subclasses)"""
        # Use cached integrals if possible
        integral2 = self._get_from_cache(lambda1, lambda2, self._integral_effort2)
        return integral2

    def tasks_player1(self, lambda1, lambda2):
        """Compute the porcentage of tasks for player 1 (must be implemented in subclasses)"""
        # Use cached integrals if possible
        integral1 = self._get_from_cache(lambda1, lambda2, self._integral_tasks1)
        return integral1

    def tasks_player2(self, lambda1, lambda2):
        """Compute the porcentage of tasks for player 2"""
        return 1 - self.tasks_player1(lambda1, lambda2)
    
    def total_effort(self, params):
        """Compute the total effort of the system."""
        lambda1, lambda2 = params
        # Use cached integrals if possible
        integral1 = self._get_from_cache(lambda1, lambda2, self._integral_effort1)
        integral2 = self._get_from_cache(lambda1, lambda2, self._integral_effort2)
        obj_function = integral1 + integral2
        print(f"\tlambda1={lambda1:.4f}, lambda2={lambda2:.4f}, Objective={obj_function:.4f}")
        return obj_function

class QPQModelMax(QPQModelBase):
    """QPQ Model for Max case."""

    def __init__(self, bidistribution: Bidistribution):
        """Initialize the Max model with an instance of Bidistribution."""
        super().__init__(bidistribution)
        self.model = "Max"

    def _integral_effort1(self, lambda1, lambda2):
        """Double integral for the computation of the effort of the player 1 (must be implemented in subclasses)."""
        result, _ = dblquad(
            lambda theta2, theta1: theta1 * self.pi(theta1, theta2),
            0, 1,
            lambda theta1: max(0, lambda1 * theta1 + lambda2), lambda theta1: 1
        )
        return result

    def _integral_effort2(self, lambda1, lambda2):
        """Compute the effort of the player 2 (must be implemented in subclasses)"""
        result, _ = dblquad(
            lambda theta1, theta2: theta2 * self.pi(theta1, theta2),
            0, 1,
            lambda theta2: max(0, (theta2 - lambda2) / lambda1), lambda theta2: 1
        )
        return result
    
    def _integral_tasks1(self, lambda1, lambda2):
        """Compute the porcentage of tasks for player 1 (must be implemented in subclasses)"""
        result, _ = dblquad(
            lambda theta2, theta1: self.tasks1(theta1, theta2) * self.pi(theta1, theta2),  # Function to integrate
            0, 1,  # Outer integral limits (theta1)
            lambda theta1: max(0, lambda1 * theta1 + lambda2),  lambda theta1: 1  # Inner integral limits (theta2)
        )
        return result
    
class QPQModelMin(QPQModelBase):
    """QPQ Model for Min case."""

    def __init__(self, bidistribution: Bidistribution):
        """Initialize the Min model with an instance of Bidistribution."""
        super().__init__(bidistribution)
        self.model = "Min"

    def _integral_effort1(self, lambda1, lambda2):
        """Double integral for the computation of the effort of the player 1."""
        result, _ = dblquad(
            lambda theta2, theta1: self.effort1(theta1, theta2) * self.pi(theta1, theta2),
            0, 1,
            lambda theta1: max(0, lambda1 * theta1 + lambda2), lambda theta1: 1
        )
        return result

    def _integral_effort2(self, lambda1, lambda2):
        """Compute the effort of the player 2"""
        result, _ = dblquad(
            lambda theta1, theta2: self.effort2(theta1, theta2) * self.pi(theta1, theta2),
            0, 1,
            lambda theta2: max(0, (theta2 - lambda2) / lambda1), lambda theta2: 1
        )
        return result
    
    def _integral_tasks1(self, lambda1, lambda2):
        """Compute the porcentage of tasks for player 1"""
        result, _ = dblquad(
            lambda theta2, theta1: self.tasks1(theta1, theta2) * self.pi(theta1, theta2),  # Function to integrate
            0, 1,  # Outer integral limits (theta1)
            lambda theta1: max(0, lambda1 * theta1 + lambda2),  lambda theta1: 1  # Inner integral limits (theta2)
        )
        return result