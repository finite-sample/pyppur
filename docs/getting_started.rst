Getting Started
===============

Installation
------------

pyppur can be installed from PyPI using pip:

.. code-block:: bash

   pip install pyppur

For development, use uv to install the dependency groups from the lockfile.

.. code-block:: bash

   git clone https://github.com/finite-sample/pyppur.git
   cd pyppur
   uv sync --locked --all-groups

Requirements
~~~~~~~~~~~~

Use Python 3.14 or later. The installer selects compatible versions of
NumPy, SciPy, scikit-learn and matplotlib. See the
`package metadata <https://github.com/finite-sample/pyppur/blob/main/pyproject.toml>`_
for the minimum versions.

Quick Example
-------------

Here's a simple example using the digits dataset:

.. code-block:: python

   import numpy as np
   from pyppur import ProjectionPursuit, Objective
   from sklearn.datasets import load_digits
   from sklearn.preprocessing import StandardScaler

   # Load and standardize data
   digits = load_digits()
   X, y = digits.data, digits.target
   scaler = StandardScaler()
   X_scaled = scaler.fit_transform(X)

   # Create and fit the model
   pp = ProjectionPursuit(
       n_components=2,
       objective=Objective.DISTANCE_DISTORTION,
       alpha=1.5,
       n_init=3,
       verbose=True
   )

   # Transform the data
   X_transformed = pp.fit_transform(X_scaled)
   print(f"Original shape: {X.shape}")
   print(f"Transformed shape: {X_transformed.shape}")

   # Evaluate the embedding
   metrics = pp.evaluate(X_scaled, y)
   for metric, value in metrics.items():
       print(f"{metric}: {value:.4f}")

Key Concepts
------------

Objectives
~~~~~~~~~~

pyppur supports two main objectives:

1. **Distance Distortion** (``Objective.DISTANCE_DISTORTION``):
   Minimizes the difference between pairwise distances in the original and projected spaces.
   
   * With nonlinearity (default): Compares distances after applying tanh transformation
   * Without nonlinearity: Compares linear projection distances

2. **Reconstruction** (``Objective.RECONSTRUCTION``):
   Minimizes reconstruction error using ridge functions.
   
   * Tied weights (default): Encoder and decoder share the same weights
   * Untied weights: Separate encoder and decoder with optional regularization

Ridge Functions
~~~~~~~~~~~~~~~

pyppur uses tanh as the ridge function: :math:`g(z) = \tanh(\alpha \cdot z)`

The steepness parameter :math:`\alpha` controls the nonlinearity:

* Small :math:`\alpha`: Nearly linear behavior
* Large :math:`\alpha`: Strong nonlinearity with saturation

Configuration Options
~~~~~~~~~~~~~~~~~~~~~

Key parameters you can adjust:

* ``n_components``: Number of output dimensions
* ``alpha``: Ridge function steepness
* ``tied_weights``: Whether to use tied encoder/decoder weights (reconstruction only)
* ``use_nonlinearity_in_distance``: Whether to apply nonlinearity in distance objective
* ``l2_reg``: L2 regularization for decoder weights (untied weights only)
* ``n_init``: Number of random starts after one PCA start
* ``max_iter``: Maximum iterations per start

Checking a fit
~~~~~~~~~~~~~~

With ``n_init=3``, the optimizer runs four times. The fit retains the lowest
finite loss, even if that run reached a limit before converging. Check the
termination message before interpreting a short run.

.. code-block:: python

    model = ProjectionPursuit(n_init=3, random_state=42).fit(X)
    report = model.optimizer_info_
    for i, run in enumerate(report["starts"]):
        print(i, run["loss"], run["nit"], run["nfev"], run["message"])
    print("Selected start", report["selected_start"])

Start 0 uses PCA. ``n_iter_`` counts iterations of the selected start.
Each iteration can evaluate the objective multiple times. L-BFGS-B also
has a separate evaluation budget of ``100 * max_iter`` by default.
TNC and COBYLA are unsupported because they limit function evaluations.

Neither ``fit`` nor ``fit_transform`` accepts sample weights.

Comparison with Other Methods
-----------------------------

pyppur vs PCA
~~~~~~~~~~~~~

* **PCA**: Finds linear projections that maximize variance
* **pyppur**: Finds nonlinear projections that optimize specific objectives (distance/reconstruction)

pyppur vs t-SNE/UMAP
~~~~~~~~~~~~~~~~~~~~

* **t-SNE/UMAP**: Focus on local neighborhood preservation
* **pyppur**: Optimizes global objectives with mathematical interpretability

Next Steps
----------

* Read the :doc:`mathematical_theory` to understand the algorithms
* Explore the :doc:`examples` for more detailed use cases
* Check the :doc:`api_reference` for complete parameter documentation