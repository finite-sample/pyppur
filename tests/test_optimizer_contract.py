"""Check public fit options against actual optimizer behavior."""

import numpy as np
import pytest
from scipy.spatial.distance import pdist
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pyppur import GridOptimizer, ProjectionPursuit, ScipyOptimizer


@pytest.fixture
def data():
    return np.random.default_rng(7).normal(size=(40, 4))


@pytest.mark.parametrize("method", ["L-BFGS-B", "l-bfgs-b", "SLSQP", "BFGS"])
def test_iteration_limit_per_start(data, method):
    model = ProjectionPursuit(max_iter=1, n_init=1, random_state=2, optimizer=method)
    projected = model.fit_transform(data)
    assert model.n_iter_ == 1
    report = model.optimizer_info_
    starts = report["starts"]
    assert len(starts) == 2
    assert all(run["nit"] == 1 and run["nfev"] > 1 for run in starts)
    assert report["selected_start"] == np.argmin([run["loss"] for run in starts])
    selected = starts[report["selected_start"]]
    assert selected["loss"] == model.best_loss_
    assert selected["success"] == report["success"]
    original = StandardScaler().fit_transform(data)
    assert model.best_loss_ == pytest.approx(
        -np.corrcoef(pdist(original), pdist(projected))[0, 1]
    )
    model.set_params(n_init=0).fit(data)
    assert len(model.optimizer_info_["starts"]) == 1


def test_unsupported_weights(data):
    model = ProjectionPursuit(n_init=0)
    weights = np.arange(1, len(data) + 1)
    with pytest.raises(TypeError, match="sample_weight"):
        model.fit_transform(data, sample_weight=weights)
    pipeline = Pipeline([("project", model), ("scale", StandardScaler())])
    with pytest.raises(TypeError, match="sample_weight"):
        pipeline.fit(data, np.ones(len(data)), project__sample_weight=weights)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("max_iter", 0),
        ("max_iter", True),
        ("max_iter", 1.5),
        ("n_init", -1),
        ("n_init", 0.5),
        ("tol", np.nan),
        ("tol", "bad"),
        ("optimizer", None),
    ],
)
def test_invalid_controls(data, key, value, monkeypatch):
    def unexpected_distance(*_args, **_kwargs):
        pytest.fail("Computed distances before validating solver controls")

    monkeypatch.setattr("pyppur.projection_pursuit.pdist", unexpected_distance)

    with pytest.raises(ValueError, match=key):
        ProjectionPursuit(**{key: value}).fit(data)


def test_conflicting_options(data):
    with pytest.raises(ValueError, match="maxiter"):
        ScipyOptimizer(lambda *_: 0.0, 1, max_iter=1, options={"maxiter": 3}).optimize(
            data
        )


def test_grid_cap(data):
    calls = []

    def objective(a, *_):
        calls.append(a)
        return float(a.sum())

    grid = GridOptimizer(objective, 2, n_directions=3, n_iterations=4, max_iter=1)
    _, _, info = grid.optimize(data)
    assert len(calls) == 2 * 3 + 1
    assert info["n_iterations"] == 1


@pytest.mark.parametrize("method", ["TNC", "cobyla"])
def test_evaluation_only_solver(data, method):
    with pytest.raises(ValueError, match="max_iter"):
        ProjectionPursuit(optimizer=method).fit(data)
