"""CLI entry point for training (Phases B4-B5). Thin wrapper — no logic here.

python scripts/train.py experiment=ftt_fedavg seed=42
python scripts/train.py --multirun experiment=fcnn_fedavg,ftt_fedavg seed=42,7,123
"""

import hydra
from omegaconf import DictConfig

from gnss_fl.run import run


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
