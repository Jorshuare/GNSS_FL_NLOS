"""CLI for Phase B6 — regenerate every paper figure (PDF) and table (LaTeX) from results/.

One command turns committed canonical results into all paper assets — the reproducibility
contract: no figure or number in the paper is produced by hand.
"""

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    raise NotImplementedError("Phase B6")


if __name__ == "__main__":
    main()
