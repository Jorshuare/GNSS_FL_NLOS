"""gnss_fl — federated learning for GNSS NLOS detection (FCNN vs FT-Transformer).

The package is consumed identically on the M1 Mac (analysis) and on Kaggle (training):
the Kaggle notebook installs this package and calls :func:`gnss_fl.run.run`, so pipeline
logic lives here once — never copy-pasted into notebook cells.
"""

__version__ = "0.1.0"
