import numpy as np
from abc import ABC, abstractmethod

class OptimizationSystem(ABC):
    def __init__(self, step_size=1e-5):
        """
        Generic Optimization System.

        Parameters:
        step_size (float): Step size for gradient calculation (default 1e-5).
        """
        self.constraints = []
        self.step_size = step_size

    @abstractmethod
    def evaluate_objective(self, x):
        """
        Evaluate the objective function at a given point (could have noise).

        Parameters:
        x (list or ndarray): The point at which to evaluate the objective function.

        Returns:
        float: The value of the objective function.
        """
        return 0

    def evaluate_constraints(self, x):
        """
        Evaluate all constraints at a given point (could have noise).

        Parameters:
        x (list or ndarray): The point at which to evaluate the constraints.

        Returns:
        list: The noisy values of all constraints.
        """
        return [constraint(x) for constraint in self.constraints]

    def compute_gradient(self, func, x):
        """
        Compute the gradient of a function using central differences.

        Parameters:
        func (function): The function to calculate the gradient for.
        x (list or ndarray): The point at which to evaluate the gradient.

        Returns:
        ndarray: The gradient of the function at the given point.
        """
        grad = np.zeros_like(x)
        for i in range(len(x)):
            x_forward = x.copy()
            x_backward = x.copy()
            x_forward[i] += self.step_size
            x_backward[i] -= self.step_size
            grad[i] = (func(x_forward) - func(x_backward)) / (2 * self.step_size)
        return grad

    def gradient_of_objective(self, x):
        """
        Compute the gradient of the objective function using central differences.

        Parameters:
        x (list or ndarray): The point at which to evaluate the gradient of the objective function.

        Returns:
        ndarray: The gradient of the objective function at the given point.
        """
        return self.compute_gradient(self.evaluate_objective, x)

    def gradient_of_constraints(self, x):
        """
        Compute the gradients of all constraints using central differences.

        Parameters:
        x (list or ndarray): The point at which to evaluate the gradients of the constraints.

        Returns:
        list: The gradients of each constraint function at the given point.
        """
        return [self.compute_gradient(constraint, x) for constraint in self.constraints]