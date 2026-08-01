"""Stage 2 CLI (Phase BD): per-satellite raw (.sat.csv) -> model-ready features (.features.csv).

Reads the Stage-1 outputs for a sequence and writes the nine-feature table (no labels yet).

    python scripts/extract_features.py
    python scripts/extract_features.py sequence=tokyo_odaiba_ublox
"""

from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig

from gnss_fl.data.pipeline.features import compute_features


@hydra.main(version_base=None, config_path="../configs/pipeline", config_name="default")
def main(cfg: DictConfig) -> None:
    out_dir = Path(cfg.out_dir)
    sat_csv = out_dir / f"{cfg.sequence}.sat.csv"
    pos_csv = out_dir / f"{cfg.sequence}.pos.csv"
    if not sat_csv.exists():
        raise FileNotFoundError(
            f"{sat_csv} not found — run scripts/solve_position.py (Stage 1) first"
        )

    sat_df = pd.read_csv(sat_csv)
    pos_df = pd.read_csv(pos_csv)
    feats = compute_features(
        sat_df,
        pos_df,
        cn0_rate_max_gap_s=cfg.features.cn0_rate_max_gap_s,
        pr_std_window=cfg.features.pr_std_window,
        l1_wavelength_m=cfg.features.l1_wavelength_m,
    )

    feat_csv = out_dir / f"{cfg.sequence}.features.csv"
    feats.to_csv(feat_csv, index=False)
    print(f"Stage 2 | {len(feats)} rows -> {feat_csv}")
    na = feats.isna().mean().mul(100).round(1)
    print("missing % per column:\n" + na.to_string())


if __name__ == "__main__":
    main()
