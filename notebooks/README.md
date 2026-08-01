# notebooks/

Exploration and the Kaggle runner only — **never** pipeline logic (that lives in
`src/gnss_fl/` and is version-controlled + tested).

## `kaggle_runner.ipynb` (created in Phase B0)

The Kaggle training notebook is a thin runner:

```python
# 1. install the package + analysis extras from the public GitHub repo
!pip install "gnss_fl[analysis] @ git+https://github.com/Jorshuare/GNSS_FL_NLOS.git"

# 2. point at the uploaded Kaggle dataset and run a config
import os
os.environ["GNSS_DATA_DIR"] = "/kaggle/input/<your-dataset-slug>"

from hydra import compose, initialize_config_dir
from gnss_fl.run import run

with initialize_config_dir(config_dir="/kaggle/working/GNSS_FL_NLOS/configs", version_base=None):
    cfg = compose(config_name="config", overrides=["experiment=ftt_fedavg", "seed=42"])
    run(cfg)

# 3. save outputs/ to /kaggle/working, then download to the Mac as a local backup
```
