"""CLI for Phase B1 — data audit: schema check, NLOS ratios, KS matrix, distribution plots."""

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    raise NotImplementedError("Phase B1")


if __name__ == "__main__":
    main()
