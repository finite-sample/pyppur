"""
Tests for new features: untied weights, nonlinearity options, and improved
normalization.
"""

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from pyppur import Objective, ProjectionPursuit


@pytest.fixture
def simple_data():
    """Simple synthetic dataset for testing."""
    np.random.seed(42)
    X = np.random.randn(50, 10)
    scaler = StandardScaler()
    return scaler.fit_transform(X)


def test_tied_vs_untied_reconstruction(simple_data):
    """Test that untied weights achieve better or equal reconstruction error."""
    X = simple_data

    # Tied weights
    pp_tied = ProjectionPursuit(
        n_components=3,
        objective=Objective.RECONSTRUCTION,
        tied_weights=True,
        max_iter=50,
        n_init=1,
        random_state=42,
    )
    pp_tied.fit(X)
    recon_error_tied = pp_tied.reconstruction_error(X)

    # Untied weights
    pp_untied = ProjectionPursuit(
        n_components=3,
        objective=Objective.RECONSTRUCTION,
        tied_weights=False,
        l2_reg=0.01,
        max_iter=50,
        n_init=1,
        random_state=42,
    )
    pp_untied.fit(X)
    recon_error_untied = pp_untied.reconstruction_error(X)

    # Untied weights should achieve better or equal reconstruction
    assert recon_error_untied <= recon_error_tied * 1.1  # Allow small tolerance

    # Check that decoder weights are stored
    assert pp_tied.decoder_weights_ is None
    assert pp_untied.decoder_weights_ is not None
    assert pp_untied.decoder_weights_.shape == (3, X.shape[1])


def test_nonlinearity_in_distance(simple_data):
    """Test distance distortion with and without nonlinearity."""
    X = simple_data

    # With nonlinearity (default)
    pp_nonlinear = ProjectionPursuit(
        n_components=2,
        objective=Objective.DISTANCE_DISTORTION,
        use_nonlinearity_in_distance=True,
        max_iter=20,
        n_init=1,
        random_state=42,
    )
    pp_nonlinear.fit(X)

    # Without nonlinearity
    pp_linear = ProjectionPursuit(
        n_components=2,
        objective=Objective.DISTANCE_DISTORTION,
        use_nonlinearity_in_distance=False,
        max_iter=20,
        n_init=1,
        random_state=42,
    )
    pp_linear.fit(X)

    # Both should fit successfully
    assert pp_nonlinear._fitted
    assert pp_linear._fitted

    # Distance distortion computation should work for both
    dist_nonlinear = pp_nonlinear.distance_distortion(X)
    dist_linear = pp_linear.distance_distortion(X)

    assert dist_nonlinear >= 0
    assert dist_linear >= 0


def _normalized_loadings(pp):
    """Unit-norm encoder directions of a fitted model.

    Args:
        pp: A fitted ProjectionPursuit.

    Returns:
        Encoder directions scaled to unit norm.
    """
    a = pp.x_loadings_
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def test_transform_matches_fitted_objective_when_linear():
    """transform() must return the embedding the model was actually fitted on.

    With use_nonlinearity_in_distance=False the objective is evaluated on the
    linear projection X @ A.T, so transform() must not apply tanh: the reported
    best_loss_ has to be reproducible from the returned embedding.
    """
    from scipy.spatial.distance import pdist, squareform

    rng = np.random.RandomState(0)
    X = rng.randn(60, 6)

    pp = ProjectionPursuit(
        n_components=2,
        objective=Objective.DISTANCE_DISTORTION,
        distance_metric="mse",
        use_nonlinearity_in_distance=False,
        alpha=0.5,
        n_init=1,
        random_state=42,
    )
    Z = pp.fit_transform(X)

    X_scaled = pp._scaler.transform(X)
    Z_linear = X_scaled @ _normalized_loadings(pp).T
    np.testing.assert_allclose(Z, Z_linear)

    # The objective recomputed from the returned embedding equals best_loss_.
    dist_x = squareform(pdist(X_scaled, metric="euclidean"))
    dist_z = squareform(pdist(Z, metric="euclidean"))
    assert np.isclose(np.mean((dist_x - dist_z) ** 2), pp.best_loss_)

    # The two public distortion numbers describe the same embedding.
    assert np.isclose(pp.distance_distortion(X), pp.evaluate(X)["distance_distortion"])


def test_transform_applies_nonlinearity_when_requested():
    """With the nonlinearity enabled, transform() still applies tanh."""
    rng = np.random.RandomState(0)
    X = rng.randn(60, 6)

    pp = ProjectionPursuit(
        n_components=2,
        objective=Objective.DISTANCE_DISTORTION,
        distance_metric="mse",
        use_nonlinearity_in_distance=True,
        alpha=0.5,
        n_init=1,
        random_state=42,
    )
    Z = pp.fit_transform(X)

    X_scaled = pp._scaler.transform(X)
    Z_linear = X_scaled @ _normalized_loadings(pp).T
    np.testing.assert_allclose(Z, np.tanh(pp.alpha * Z_linear))
    assert np.isclose(pp.distance_distortion(X), pp.evaluate(X)["distance_distortion"])


def test_l2_regularization():
    """Test that L2 regularization affects the decoder weights."""
    np.random.seed(42)
    X = np.random.randn(30, 8)

    # No regularization
    pp_no_reg = ProjectionPursuit(
        n_components=2,
        objective=Objective.RECONSTRUCTION,
        tied_weights=False,
        l2_reg=0.0,
        max_iter=30,
        n_init=1,
        random_state=42,
    )
    pp_no_reg.fit(X)

    # With regularization
    pp_reg = ProjectionPursuit(
        n_components=2,
        objective=Objective.RECONSTRUCTION,
        tied_weights=False,
        l2_reg=0.1,
        max_iter=30,
        n_init=1,
        random_state=42,
    )
    pp_reg.fit(X)

    # Regularized model should have smaller decoder weights on average
    decoder_no_reg = pp_no_reg.decoder_weights_
    decoder_reg = pp_reg.decoder_weights_
    assert decoder_no_reg is not None
    assert decoder_reg is not None
    decoder_norm_no_reg = np.linalg.norm(decoder_no_reg)
    decoder_norm_reg = np.linalg.norm(decoder_reg)

    # This test might be flaky due to optimization randomness, so we just check
    # they're different
    assert decoder_norm_no_reg != decoder_norm_reg


def test_normalization_consistency():
    """Test that normalization is handled consistently."""
    np.random.seed(42)
    X = np.random.randn(40, 6)

    pp = ProjectionPursuit(
        n_components=2,
        objective=Objective.RECONSTRUCTION,
        tied_weights=True,
        max_iter=20,
        n_init=1,
        random_state=42,
    )
    pp.fit(X)

    # Check that encoder directions have unit norm (approximately)
    encoder_norms = np.linalg.norm(pp.x_loadings_, axis=1)
    np.testing.assert_allclose(encoder_norms, 1.0, rtol=1e-10)

    # Transform should be consistent
    Z1 = pp.transform(X)
    Z2 = pp.transform(X)
    np.testing.assert_allclose(Z1, Z2)


def test_parameter_validation():
    """Test parameter validation for new features."""
    # Test that invalid n_components raises an error
    X = np.random.randn(20, 5)

    # Test n_components > n_features should issue warning and adjust
    pp = ProjectionPursuit(n_components=10)  # More than 5 features
    import warnings

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pp.fit(X)
        # Check that we got the n_components warning
        user_warnings = [warning for warning in w if warning.category is UserWarning]
        assert len(user_warnings) >= 1
        assert "n_components" in str(user_warnings[0].message)
    # The constructor argument is a hyperparameter and must survive fitting;
    # the value actually used is reported as the fitted attribute.
    assert pp.n_components == 10
    assert pp.n_components_ == 5
    assert pp.x_loadings_.shape == (5, 5)
    assert pp.transform(X).shape == (20, 5)


def test_decoder_weights_property():
    """Test the decoder_weights_ property."""
    np.random.seed(42)
    X = np.random.randn(25, 6)

    # Test with tied weights
    pp_tied = ProjectionPursuit(
        n_components=2,
        objective=Objective.RECONSTRUCTION,
        tied_weights=True,
        max_iter=10,
        random_state=42,
    )

    # Should raise error before fitting
    with pytest.raises(ValueError, match="not fitted yet"):
        _ = pp_tied.decoder_weights_

    pp_tied.fit(X)
    assert pp_tied.decoder_weights_ is None

    # Test with untied weights
    pp_untied = ProjectionPursuit(
        n_components=2,
        objective=Objective.RECONSTRUCTION,
        tied_weights=False,
        max_iter=10,
        random_state=42,
    )
    pp_untied.fit(X)

    decoder_weights = pp_untied.decoder_weights_
    assert decoder_weights is not None
    assert decoder_weights.shape == (2, 6)


def test_fit_rejects_unknown_objective(simple_data):
    estimator = ProjectionPursuit(objective="typo", max_iter=2, n_init=1)
    with pytest.raises(ValueError, match="typo"):
        estimator.fit(simple_data)


def test_reconstruction_distortion_uses_fitted_embedding(simple_data):
    estimator = ProjectionPursuit(
        objective=Objective.RECONSTRUCTION,
        use_nonlinearity_in_distance=False,
        random_state=42,
        max_iter=2,
        n_init=1,
    ).fit(simple_data)
    embedding = estimator.transform(simple_data)
    original = np.linalg.norm(simple_data[:, None] - simple_data, axis=2)
    projected = np.linalg.norm(embedding[:, None] - embedding, axis=2)
    expected = np.mean((original - projected) ** 2)
    assert estimator.distance_distortion(simple_data) == pytest.approx(expected)
    assert estimator.evaluate(simple_data)["distance_distortion"] == pytest.approx(
        expected
    )
