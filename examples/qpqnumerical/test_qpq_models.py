import unittest
from unittest.mock import MagicMock
from bivariate_distribution import Bidistribution
from qpq_models import QPQModelMax
from qpq_models import QPQModelMin

class TestQPQModels(unittest.TestCase):
    """Unit tests for QPQ models (Min and Max)."""

    def setUp(self):
        """Set up a Bidistribution instance."""
        # Parameters for the beta distributions (alpha and beta)
        num_cluster1 = 1
        num_cluster2 = 1
        alpha_x, beta_x = 1, num_cluster1  # Parameters for player 1
        alpha_y, beta_y = 1, num_cluster2  # Parameters for player 2
        theta = 0
        copula = 'independent'

        self.bidistribution = Bidistribution(alpha_x, beta_x, alpha_y, beta_y, copula_type=copula, theta=theta)

        self.qpq_max = QPQModelMax(self.bidistribution)
        self.qpq_min = QPQModelMin(self.bidistribution)

    def test_initialization(self):
        """Test if models initialize correctly with the given Bidistribution."""
        self.assertEqual(self.qpq_max.model, "Max")
        self.assertEqual(self.qpq_min.model, "Min")

    def test_tasks1_integral01(self):
        """Test task percentage integral for player 1 in both models."""
        lambda1 = 1.0
        lambda2 = 0.0

        result_max = self.qpq_max._integral_tasks1(lambda1, lambda2)
        result_min = self.qpq_min._integral_tasks1(lambda1, lambda2)

        self.assertAlmostEqual(result_max, 1/2)
        self.assertAlmostEqual(result_min, 1/2)

    def test_tasks2_computation(self):
        """Test that tasks2 is correctly computed as 1 - tasks1."""
        lambda1 = 1.0
        lambda2 = 0.0

        result_max = self.qpq_max.tasks_player2(lambda1, lambda2)
        result_min = self.qpq_min.tasks_player2(lambda1, lambda2)

        self.assertAlmostEqual(result_max, 1 - self.qpq_max.tasks_player1(lambda1, lambda2))
        self.assertAlmostEqual(result_min, 1 - self.qpq_min.tasks_player1(lambda1, lambda2))
    
    def test_cache_usage(self):
        """Test that the cache stores and retrieves values correctly."""
        lambda1, lambda2 = 0.5, 0.5

        # Compute and store values in cache
        result1 = self.qpq_max.effort_player1(lambda1, lambda2)
        result2 = self.qpq_max.effort_player2(lambda1, lambda2)

        # Check that the first computed value was evicted
        key = (0.5, 0.5, '_integral_effort1')
        self.assertIn(key, self.qpq_max._cache)

        cached_result1 = self.qpq_max.effort_player1(lambda1, lambda2)
        cached_result2 = self.qpq_max.effort_player2(lambda1, lambda2)

        # Ensure the results match the original computation
        self.assertEqual(result1, cached_result1)
        self.assertEqual(result2, cached_result2)


    def test_cache_eviction(self):
        """Test that the cache correctly evicts old values when exceeding its size."""
        cache_size = 3
        self.qpq_max.cache_size = cache_size  # Reduce cache size for test

        # Insert values into the cache
        params = [(0.1, 0.1), (0.2, 0.2), (0.3, 0.3), (0.4, 0.4)]
        for lambda1, lambda2 in params:
            self.qpq_max.effort_player1(lambda1, lambda2)

        # Check that the first computed value was evicted
        key = (0.1, 0.1, '_integral_effort1')
        self.assertNotIn(key, self.qpq_max._cache)
    
    
    # TODO: test more methods

if __name__ == "__main__":
    unittest.main()
