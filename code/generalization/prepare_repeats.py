"""Extract official repeat trials in session, stimulus, and released voxel order."""
import argparse
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def extract(archive, split, output):
    with np.load(split) as sp:
        names = sp["stimulus"][sp["test"]]
    sessions = np.arange(1, 13)
    result = dict(stimulus=names, sessions=sessions)
    with ZipFile(archive) as source:
        for sub in ("01", "02", "03"):
            prefix = "betas_csv/sub-" + sub + "_"
            stim = pd.read_csv(source.open(prefix + "StimulusMetadata.csv"))
            vox = pd.read_csv(source.open(prefix + "VoxelMetadata.csv"))
            repeat = stim.loc[stim.trial_type.eq("test")].set_index(["session", "stimulus"])
            order = pd.MultiIndex.from_product([sessions, names], names=repeat.index.names)
            assert len(repeat) == len(order) == 1200 and repeat.index.is_unique
            trials = repeat.loc[order, "trial_id"].to_numpy()
            masks = {k: vox[k].eq(1) for k in ("V1", "hV4")}
            masks["LOC"] = vox.lLOC.eq(1) | vox.rLOC.eq(1)
            ids = vox.loc[masks["V1"] | masks["hV4"] | masks["LOC"], "voxel_id"]
            pos = {v: i for i, v in enumerate(ids)}
            values = np.full((len(ids), len(order)), np.nan, dtype=np.float32)
            with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
                h5 = Path(tmp) / "responses.h5"
                print("Extracting sub-" + sub, flush=True)
                with source.open(prefix + "ResponseData.h5") as src, h5.open("wb") as target:
                    shutil.copyfileobj(src, target, 8 << 20)
                with pd.HDFStore(h5, "r") as store:
                    key, = store.keys()
                    for start in range(0, len(vox), 256):
                        chunk = store.select(key, start=start, stop=start + 256)
                        chunk = chunk.loc[chunk.voxel_id.isin(pos)].set_index("voxel_id")
                        if len(chunk):
                            chunk.columns = pd.to_numeric(chunk.columns).astype(int)
                            columns = [pos[v] for v in chunk.index]
                            assert np.isnan(values[columns, 0]).all()
                            values[columns] = chunk.loc[:, trials].to_numpy()
            assert np.isfinite(values).all()
            for roi, mask in masks.items():
                region = vox.loc[mask, "voxel_id"].to_numpy()
                result[roi + sub] = values[[pos[v] for v in region]].T.reshape(12, 100, -1)
                result[roi + "_ids" + sub] = region
            print("Recovered all 1,200 repeat presentations", sub, flush=True)
    np.savez_compressed(output, **result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "split", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    extract(a.archive, a.split, a.output)
