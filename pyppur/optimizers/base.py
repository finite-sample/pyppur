"""Base class for optimization methods."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable


def check_count(name: str, value: int, minimum: int = 1) -> None:
    """Reject fractional counts and booleans before starting optimization."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")


class BaseOptimizer(ABC):
    """Abstract base class for projection pursuit optimizers.

    All optimizer implementations should inherit from this class
    and implement the required methods.
    """

    def __init__(
        self,
        objective_func: Callable[..., float],
        n_components: int,
        max_iter: int = 1000,
        tol: float = 1e-6,
        random_state: int | None = None,
        verbose: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize the optimizer.

        Args:
            objective_func: Objective function to minimize.
            n_components: Number of projection components.
            max_iter: Maximum number of iterations.
            tol: Tolerance for convergence.
            random_state: Random seed for reproducibility.
            verbose: Whether to log progress information.
            **kwargs: Additional keyword arguments.
        """
        check_count("max_iter", max_iter)
        if (
            isinstance(tol, bool)
            or not isinstance(tol, (float, int, np.floating, np.integer))
            or not np.isfinite(tol)
            or tol < 0
        ):
            raise ValueError("tol must be finite and nonnegative")
        self.objective_func = objective_func
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.verbose = verbose
        self.kwargs = kwargs

        # Private stream, so constructing or running an optimizer never disturbs
        # the caller's global NumPy random state.
        self.rng = np.random.RandomState(random_state)

    @abstractmethod
    def optimize(
        self, X: np.ndarray, initial_guess: np.ndarray | None = None, **kwargs: Any
    ) -> tuple[np.ndarray, float, dict[str, Any]]:
        """Optimize the projection directions.

        Args:
            X: Input data, shape (n_samples, n_features).
            initial_guess: Optional initial guess for projection directions.
            **kwargs: Additional arguments for the objective function.

        Returns:
            Tuple containing:
                - Optimized projection directions, shape (n_components, n_features)
                - Final objective value
                - Additional optimizer information
        """
