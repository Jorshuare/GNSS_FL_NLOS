"""Stage 1 CLI (Phase BD): RINEX -> position solution (.pos.csv) + per-satellite raw (.sat.csv).

python scripts/solve_position.py
python scripts/solve_position.py obs_file=Tokyo/Odaiba/rover_ublox.obs \
    nav_file=Tokyo/Odaiba/base.nav sequence=tokyo_odaiba_ublox
"""

from pathlib import Path

import hydra
from omegaconf import DictConfig

from gnss_fl.data.pipeline.solve import solve_sequence


@hydra.main(version_base=None, config_path="../configs/pipeline", config_name="default")
def main(cfg: DictConfig) -> None:
    data_dir = Path(cfg.data_dir)
    obs_path = str(data_dir / cfg.obs_file)
    nav_path = str(data_dir / cfg.nav_file)

    print(f"Stage 1 | obs={obs_path}\n        | nav={nav_path}")
    pos_df, sat_df = solve_sequence(
        obs_path,
        nav_path,
        list(cfg.positioning.constellations),
        cfg.positioning.elevation_mask_deg,
    )

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pos_csv = out_dir / f"{cfg.sequence}.pos.csv"
    sat_csv = out_dir / f"{cfg.sequence}.sat.csv"
    pos_df.to_csv(pos_csv, index=False)
    sat_df.to_csv(sat_csv, index=False)

    print(f"\nepochs solved : {len(pos_df)}  -> {pos_csv}")
    print(f"sat records   : {len(sat_df)}  -> {sat_csv}")
    if len(pos_df):
        print(
            f"median position: lat={pos_df.lat_deg.median():.5f} "
            f"lon={pos_df.lon_deg.median():.5f} h={pos_df.height_m.median():.1f} "
            f"| median PDOP={pos_df.pdop.median():.1f}"
        )
        valid = sat_df["valid"].mean() * 100
        print(
            f"satellites/epoch median={pos_df.n_sats.median():.0f} | "
            f"{valid:.0f}% of sat records valid (RTKLIB vs flag)"
        )


if __name__ == "__main__":
    main()
