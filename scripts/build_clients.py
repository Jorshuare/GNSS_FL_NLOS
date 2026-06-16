"""CLI for Phase B2 — build isolated client splits + global test set; run isolation checks."""

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    raise NotImplementedError("Phase B2")


if __name__ == "__main__":
    main()
