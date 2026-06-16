"""Config integrity: every experiment config composes and carries the expected keys.

This catches broken Hydra defaults/overrides before any training is attempted.
"""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")
EXPERIMENTS = ["fcnn_fedavg", "ftt_fedavg", "fcnn_crosscity", "ftt_crosscity"]


def test_base_config_composes():
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config")
    assert cfg.seed == 42
    assert cfg.model.name == "fcnn"
    assert cfg.strategy.name == "fedavg"


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_experiment_configs_compose(experiment):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=[f"experiment={experiment}"])
    assert cfg.experiment_name == experiment
    assert cfg.model.name in {"fcnn", "ft_transformer"}


def test_strategy_invariants():
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=["experiment=ftt_fedavg"])
    # Non-negotiables from the method (CLAUDE.md): E=1 and gradient clipping at 1.0.
    assert cfg.strategy.local_epochs == 1
    assert cfg.strategy.grad_clip_norm == 1.0
