"""CLI for Phase B6 — aggregate outputs/**/metrics.csv into canonical results/*.csv."""

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    raise NotImplementedError("Phase B6")


if __name__ == "__main__":
    main()
