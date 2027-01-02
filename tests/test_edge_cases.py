"""
Tests for edge cases and error handling.
"""

import numpy as np
import pytest

from pyppur import Objective, ProjectionPursuit


def test_projection_pursuit_edge_cases():
    """Test ProjectionPursuit with edge cases."""

    # Test with very small dataset
    X_small = np.random.randn(3, 2)
    pp = ProjectionPursuit(n_components=1, random_state=42, max_iter=5)

    # Should work with small dataset
    Z = pp.fit_transform(X_small)
    assert Z.shape == (3, 1)

    # Test with single component
    X = np.random.randn(20, 5)
    pp = ProjectionPursuit(n_components=1, random_state=42)

    Z = pp.fit_transform(X)
    assert Z.shape == (20, 1)

    # Test with n_components equal to n_features
    X = np.random.randn(50, 3)
    pp = ProjectionPursuit(n_components=3, random_state=42, max_iter=5)

    Z = pp.fit_transform(X)
    assert Z.shape == (50, 3)


def test_projection_pursuit_scaling_options():
    """Test different scaling options."""
    X = np.random.randn(30, 4) * 10 + 5  # Data with different scale and offset

    # Test no scaling
    pp_none = ProjectionPursuit(center=False, scale=False, random_state=42, max_iter=5)
    Z_none = pp_none.fit_transform(X)

    # Test centering only
    pp_center = ProjectionPursuit(center=True, scale=False, random_state=42, max_iter=5)
    Z_center = pp_center.fit_transform(X)

    # Test scaling only
    pp_scale = ProjectionPursuit(center=False, scale=True, random_state=42, max_iter=5)
    Z_scale = pp_scale.fit_transform(X)

    # Test both centering and scaling
    pp_both = ProjectionPursuit(center=True, scale=True, random_state=42, max_iter=5)
    Z_both = pp_both.fit_transform(X)

    # All should produce valid results
    for Z in [Z_none, Z_center, Z_scale, Z_both]:
        assert Z.shape == (30, 2)
        assert not np.any(np.isnan(Z))
        assert np.all(np.isfinite(Z))


def test_projection_pursuit_weight_by_distance():
    """Test weight_by_distance option."""
    X = np.random.default_rng(7).normal(size=(20, 4))

    # Test without weighting
    pp_no_weight = ProjectionPursuit(
        objective=Objective.DISTANCE_DISTORTION,
        distance_metric="mse",
        weight_by_distance=False,
        random_state=42,
        max_iter=5,
    )
    Z_no_weight = pp_no_weight.fit_transform(X)

    # Test with weighting
    pp_weight = ProjectionPursuit(
        objective=Objective.DISTANCE_DISTORTION,
        distance_metric="mse",
        weight_by_distance=True,
        random_state=42,
        max_iter=5,
    )
    Z_weight = pp_weight.fit_transform(X)

    # Both should work
    assert Z_no_weight.shape == Z_weight.shape == (20, 2)

    assert not np.allclose(Z_no_weight, Z_weight)


def test_projection_pursuit_different_optimizers():
    """Test different optimizer settings."""
    X = np.random.randn(30, 5)

    optimizers = ["L-BFGS-B", "SLSQP"]

    for optimizer in optimizers:
        pp = ProjectionPursuit(
            optimizer=optimizer, random_state=42, max_iter=10, n_init=1
        )

        Z = pp.fit_transform(X)
        assert Z.shape == (30, 2)
        assert not np.any(np.isnan(Z))


def test_projection_pursuit_reconstruction_consistency():
    """Test that reconstruction works consistently."""
    X = np.random.randn(25, 4)

    # Test reconstruction objective
    pp_recon = ProjectionPursuit(
        objective=Objective.RECONSTRUCTION,
        random_state=42,
        max_iter=10,
    )
    pp_recon.fit(X)

    # Test reconstruction
    X_hat = pp_recon.reconstruct(X)
    assert X_hat.shape == X.shape

    # Reconstruction error should be non-negative
    recon_error = pp_recon.reconstruction_error(X)
    assert recon_error >= 0.0

    # Test distance distortion objective
    pp_dist = ProjectionPursuit(
        objective=Objective.DISTANCE_DISTORTION,
        random_state=42,
        max_iter=10,
    )
    pp_dist.fit(X)

    # Test reconstruction (should work even for distance objective)
    X_hat_dist = pp_dist.reconstruct(X)
    assert X_hat_dist.shape == X.shape

    # Distance distortion should be non-negative
    dist_distortion = pp_dist.distance_distortion(X)
    assert dist_distortion >= 0.0


def test_projection_pursuit_properties():
    """Test ProjectionPursuit properties."""
    X = np.random.randn(20, 3)

    pp = ProjectionPursuit(random_state=42, max_iter=5)
    pp.fit(X)

    # Test properties
    assert hasattr(pp, "x_loadings_")
    assert hasattr(pp, "loss_curve_")
    assert hasattr(pp, "best_loss_")
    assert hasattr(pp, "fit_time_")
    assert hasattr(pp, "optimizer_info_")

    # Check property types and values
    assert isinstance(pp.x_loadings_, np.ndarray)
    assert pp.x_loadings_.shape == (2, 3)

    assert isinstance(pp.loss_curve_, list)
    assert len(pp.loss_curve_) > 0

    assert isinstance(pp.best_loss_, float)
    # Note: best_loss_ can be negative for correlation metric (we minimize -correlation)

    assert isinstance(pp.fit_time_, float)
    assert pp.fit_time_ >= 0.0

    assert isinstance(pp.optimizer_info_, dict)


def test_evaluation_metrics_edge_cases():
    """Test evaluation metrics with edge cases."""
    X = np.random.RandomState(42).randn(15, 3)

    pp = ProjectionPursuit(random_state=42, max_iter=5)
    pp.fit(X)

    # Test evaluation without labels
    metrics_no_labels = pp.evaluate(X)
    expected_keys = {"trustworthiness", "distance_distortion", "reconstruction_error"}
    assert set(metrics_no_labels.keys()) == expected_keys

    # Test evaluation with labels. Assigned rather than drawn: randint(0, 3)
    # over 15 points sometimes leaves a class with a single member, which
    # makes silhouette undefined and the suite fail intermittently.
    labels = np.array([0] * 5 + [1] * 5 + [2] * 5)
    metrics_with_labels = pp.evaluate(X, labels=labels)
    expected_keys.add("silhouette")
    assert set(metrics_with_labels.keys()) == expected_keys

    # Test trustworthiness with different n_neighbors
    trust_k3 = pp.compute_trustworthiness(X, n_neighbors=3)
    trust_k5 = pp.compute_trustworthiness(X, n_neighbors=5)

    assert 0.0 <= trust_k3 <= 1.0
    assert 0.0 <= trust_k5 <= 1.0

    # Test silhouette with edge case labels
    labels_edge = np.array([0] * 7 + [1] * 8)  # Two groups
    silhouette = pp.compute_silhouette(X, labels_edge)
    assert -1.0 <= silhouette <= 1.0


def test_does_not_touch_global_random_state():
    """Constructing or fitting must not reseed the caller's global NumPy RNG."""
    X = np.random.RandomState(0).randn(20, 4)

    np.random.seed(123)
    expected = np.random.rand(3)

    np.random.seed(123)
    ProjectionPursuit(random_state=7, max_iter=5, n_init=1)
    after_construction = np.random.rand(3)
    np.testing.assert_array_equal(after_construction, expected)

    np.random.seed(123)
    ProjectionPursuit(random_state=7, max_iter=5, n_init=1).fit(X)
    after_fit = np.random.rand(3)
    np.testing.assert_array_equal(after_fit, expected)


def test_loss_curve_is_reset_on_refit():
    """Refitting starts a fresh loss curve rather than appending to the old one."""
    X = np.random.RandomState(0).randn(40, 5)

    pp = ProjectionPursuit(n_components=2, n_init=2, max_iter=5, random_state=1)
    pp.fit(X)
    first = list(pp.loss_curve_)
    assert len(first) > 0

    pp.fit(X)
    assert pp.loss_curve_ == first


def test_fit_does_not_mutate_n_components():
    """fit() must not overwrite the n_components hyperparameter."""
    X = np.random.RandomState(0).randn(30, 3)

    pp = ProjectionPursuit(n_components=5, n_init=1, max_iter=5, random_state=1)
    with pytest.warns(UserWarning, match="n_components"):
        pp.fit(X)

    assert pp.n_components == 5
    assert pp.n_components_ == 3


def test_random_state_reproducibility():
    """Test that random_state ensures reproducibility."""
    np.random.seed(42)  # Fix the data generation seed
    X = np.random.randn(20, 4)

    # Same random state should give same results
    pp1 = ProjectionPursuit(random_state=123, max_iter=5, n_init=1)
    pp2 = ProjectionPursuit(random_state=123, max_iter=5, n_init=1)

    Z1 = pp1.fit_transform(X)
    Z2 = pp2.fit_transform(X)

    # Results should be very similar (allowing for small numerical differences)
    assert np.allclose(Z1, Z2, rtol=1e-8)

    # Just check that the method works - reproducibility is the main test
    assert Z1.shape == Z2.shape == (20, 2)


def test_transform_on_new_data():
    """Test transforming new data after fitting."""
    np.random.seed(42)
    X_train = np.random.randn(30, 5)
    X_test = np.random.randn(10, 5)

    pp = ProjectionPursuit(random_state=42, max_iter=5, center=True, scale=True)
    pp.fit(X_train)

    # Transform training data
    Z_train = pp.transform(X_train)
    assert Z_train.shape == (30, 2)

    # Transform test data (same number of features)
    Z_test = pp.transform(X_test)
    assert Z_test.shape == (10, 2)

    # Both should be valid
    assert not np.any(np.isnan(Z_train))
    assert not np.any(np.isnan(Z_test))

    # Test reconstruction on new data
    X_test_hat = pp.reconstruct(X_test)
    assert X_test_hat.shape == X_test.shape

    # Test evaluation on new data
    labels_test = np.random.randint(0, 2, size=10)
    metrics_test = pp.evaluate(X_test, labels=labels_test)

    assert "trustworthiness" in metrics_test
    assert "silhouette" in metrics_test
    assert "distance_distortion" in metrics_test
    assert "reconstruction_error" in metrics_test


@pytest.mark.parametrize("metric", ["correlation", "spearman"])
def test_correlation_rejects_inverse_distance_weights(metric):
    model = ProjectionPursuit(
        distance_metric=metric, weight_by_distance=True, max_iter=2
    )
    with pytest.raises(ValueError, match=r"weight_by_distance.*mse"):
        model.fit(np.random.default_rng(43).normal(size=(12, 3)))


@pytest.mark.parametrize("metric", ["correlation", "spearman"])
def test_correlation_rejects_equidistant_data(metric):
    model = ProjectionPursuit(distance_metric=metric, max_iter=2)
    with pytest.raises(ValueError, match=r"constant.*distances"):
        model.fit(np.eye(3))
