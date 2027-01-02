"""Grid-based optimizer for projection pursuit."""

import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from pyppur.optimizers.base import BaseOptimizer, check_count

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)


class GridOptimizer(BaseOptimizer):
    """Optimizer using a grid-based search approach.

    This optimizer is particularly useful for projection indices that are not
    differentiable or have many local minima. It systematically explores the
    space of projection directions using a grid-based approach.
    """

    def __init__(
        self,
        objective_func: Callable[..., float],
        n_components: int,
        n_directions: int = 250,
        n_iterations: int = 10,
        max_iter: int = 1000,
        tol: float = 1e-6,
        random_state: int | None = None,
        verbose: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize the grid optimizer.

        Args:
            objective_func: Objective function to minimize.
            n_components: Number of projection components.
            n_directions: Number of random directions to generate per iteration.
            n_iterations: Number of refinement iterations.
            max_iter: Upper bound on refinement rounds per component.
            tol: Tolerance for convergence.
            random_state: Random seed for reproducibility.
            verbose: Whether to print progress information.
            **kwargs: Additional keyword arguments for the optimizer.
        """
        super().__init__(
            objective_func=objective_func,
            n_components=n_components,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
            verbose=verbose,
            **kwargs,
        )
        self.n_directions = n_directions
        check_count("n_iterations", n_iterations)
        check_count("n_directions", n_directions)
        self.n_iterations = n_iterations

    @property
    def _rounds(self) -> int:
        return min(self.n_iterations, self.max_iter)

    def _generate_random_directions(
        self, n_features: int, n_directions: int
    ) -> np.ndarray:
        """Generate random unit directions.

        Args:
            n_features: Number of features in the data.
            n_directions: Number of directions to generate.

        Returns:
            Random directions, shape (n_directions, n_features).
        """
        directions = self.rng.randn(n_directions, n_features)
        return directions / np.linalg.norm(directions, axis=1, keepdims=True)

    def _evaluate_direction(
        self,
        X: np.ndarray,
        best_directions: np.ndarray,
        component: int,
        direction: np.ndarray,
        kwargs: dict[str, Any],
    ) -> float:
        """Score ``direction`` as component ``component`` given those before it.

        Writes ``direction`` into ``best_directions[component]`` in place, so the
        row holds the last candidate evaluated until the caller overwrites it.

        Args:
            X: Input data, shape (n_samples, n_features).
            best_directions: Directions found so far, shape
                (n_components, n_features); modified in place.
            component: Index of the component being optimized.
            direction: Candidate direction, shape (n_features,).
            kwargs: Extra objective arguments, passed positionally in order.

        Returns:
            Objective value over the first ``component + 1`` directions.
        """
        best_directions[component] = direction
        return self.objective_func(
            best_directions[: component + 1].flatten(),
            X,
            component + 1,
            *kwargs.values(),
        )

    def _optimize_sequential(
        self, X: np.ndarray, initial_directions: np.ndarray | None = None, **kwargs: Any
    ) -> tuple[np.ndarray, float, list[float]]:
        """Optimize projection directions sequentially.

        This method finds one direction at a time, optimizing each direction
        while keeping the previous ones fixed.

        Args:
            X: Input data, shape (n_samples, n_features).
            initial_directions: Optional initial directions.
            **kwargs: Additional arguments for the objective function.

        Returns:
            Tuple containing:
                - Optimized projection directions
                - Final objective value
                - Loss values for each component
        """
        _n_samples, n_features = X.shape
        best_directions = np.zeros((self.n_components, n_features))
        loss_values = []

        # Use initial directions if provided
        if (
            initial_directions is not None
            and initial_directions.shape[0] >= self.n_components
        ):
            for i in range(self.n_components):
                best_directions[i] = initial_directions[i]

            # Normalize
            best_directions = best_directions / np.linalg.norm(
                best_directions, axis=1, keepdims=True
            )

        # Optimize each direction sequentially
        for component in range(self.n_components):
            if self.verbose:
                logger.info(
                    "Optimizing component %d/%d", component + 1, self.n_components
                )
            best_loss = np.inf
            best_direction = None

            # If we already have an initial direction for this component, use it
            if (
                initial_directions is not None
                and component < initial_directions.shape[0]
            ):
                current_direction = initial_directions[component]
                current_direction = current_direction / np.linalg.norm(
                    current_direction
                )

                current_loss = self._evaluate_direction(
                    X, best_directions, component, current_direction, kwargs
                )

                if current_loss < best_loss:
                    best_loss = current_loss
                    best_direction = current_direction

            # Perform iterations to refine the direction
            for iteration in range(self._rounds):
                if self.verbose:
                    logger.info("  Iteration %d/%d", iteration + 1, self._rounds)
                # Generate random directions
                if iteration == 0 and best_direction is None:
                    # First iteration: completely random directions
                    directions = self._generate_random_directions(
                        n_features, self.n_directions
                    )
                else:
                    # Later iterations: perturb the best direction so far
                    if best_direction is None:
                        best_direction = self._generate_random_directions(
                            n_features, 1
                        )[0]

                    # Generate perturbation scale based on iteration
                    scale = 1.0 / (iteration + 1)

                    # Generate perturbations around the best direction
                    directions = self.rng.randn(self.n_directions, n_features) * scale
                    directions = directions + best_direction
                    directions = directions / np.linalg.norm(
                        directions, axis=1, keepdims=True
                    )

                # Evaluate each direction
                for direction in directions:
                    loss = self._evaluate_direction(
                        X, best_directions, component, direction, kwargs
                    )

                    if loss < best_loss:
                        best_loss = loss
                        best_direction = direction

                if self.verbose:
                    logger.info("    Best loss: %s", best_loss)

            # Update the best directions with the best one found
            best_directions[component] = best_direction
            loss_values.append(best_loss)

            if self.verbose:
                logger.info(
                    "  Component %d optimized, loss: %s", component + 1, best_loss
                )

        # Final evaluation with all components
        objective_args = (
            (X, self.n_components)
            if len(kwargs) == 0
            else (X, self.n_components, *kwargs.values())
        )
        final_loss = self.objective_func(best_directions.flatten(), *objective_args)

        return best_directions, final_loss, loss_values

    def optimize(
        self, X: np.ndarray, initial_guess: np.ndarray | None = None, **kwargs: Any
    ) -> tuple[np.ndarray, float, dict[str, Any]]:
        """Optimize the projection directions using a grid-based approach.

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
        # Run sequential optimization
        best_directions, final_loss, loss_values = self._optimize_sequential(
            X, initial_directions=initial_guess, **kwargs
        )

        # Prepare additional information
        info = {
            "success": True,
            "message": "Grid optimization completed",
            "n_iterations": self._rounds,
            "n_directions": self.n_directions,
            "loss_per_component": loss_values,
        }

        return best_directions, final_loss, info
