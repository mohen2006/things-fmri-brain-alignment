"""Prepare the V1 and hV4 matrices from the official Figshare table v2 ZIP."""
import argparse
import hashlib
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def trials(frame):
    main = frame.loc[frame.trial_type == "train"].sort_values("stimulus")
    repeat = frame.loc[frame.trial_type == "test"]
    if (len(frame) != 9840 or frame.trial_id.duplicated().any() or len(main) != 8640
            or main.stimulus.duplicated().any() or main.concept.nunique() != 720
            or not main.groupby("concept").size().eq(12).all()):
        raise ValueError("Unexpected official main trial counts or IDs")
    groups = repeat.groupby("stimulus", sort=True)
    if (len(groups) != 100 or not groups.size().eq(12).all()
            or not groups.session.nunique().eq(12).all()
            or set(main.stimulus) & set(repeat.stimulus)):
        raise ValueError("Expected 100 independent test stimuli, each in 12 sessions")
    return main, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="new LOC .npz")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    digest = hashlib.md5()
    with args.archive.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != "5f8c5f136c780169a98ee4baf27d1d96":
        raise ValueError("Source differs from official Figshare v2 betas_csv.zip")
    convert(args.archive, args.output)


def convert(source, output):
    data = {}
    with zipfile.ZipFile(source) as archive:
        for subject in ("01", "02", "03"):
            prefix = "betas_csv/sub-" + subject + "_"
            stim = pd.read_csv(archive.open(prefix + "StimulusMetadata.csv"))
            vox = pd.read_csv(archive.open(prefix + "VoxelMetadata.csv"),
                              usecols=["voxel_id","V1","hV4"])
            mask = vox[["V1","hV4"]].fillna(0)
            if vox.voxel_id.duplicated().any() or not mask.isin([0, 1]).all().all():
                raise ValueError("Invalid voxel metadata")
            ids = vox.loc[mask.astype(bool).any(axis=1), "voxel_id"]
            pos = {key: i for i, key in enumerate(ids)}
            if not pos:
                raise ValueError("Empty LOC")
            seen = set()
            brain = np.empty((len(stim), len(ids)), dtype=np.float32)
            with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
                h5 = Path(tmp) / "response.h5"
                print("Extracting sub-" + subject, flush=True)
                with archive.open(prefix + "ResponseData.h5") as src, h5.open("wb") as dest:
                    shutil.copyfileobj(src, dest, 8 << 20)
                with pd.HDFStore(h5, "r") as store:
                    key, = store.keys()
                    for start in range(0, len(vox), 256):
                        chunk = store.select(key, start=start, stop=start + 256)
                        chunk = chunk.loc[chunk.voxel_id.isin(pos)].set_index("voxel_id")
                        if chunk.empty:
                            continue
                        if chunk.index.has_duplicates or seen.intersection(chunk.index):
                            raise ValueError("Duplicated voxel in HDF5")
                        chunk.columns = pd.to_numeric(chunk.columns).astype(int)
                        if chunk.columns.has_duplicates or set(chunk.columns) != set(stim.trial_id):
                            raise ValueError("Trial labels differ from release metadata")
                        seen.update(chunk.index)
                        brain[:, [pos[i] for i in chunk.index]] = chunk.loc[:, stim.trial_id].to_numpy().T
            if seen != set(ids) or not np.isfinite(brain).all():
                raise ValueError("Missing or invalid voxel responses")
            main_rows, groups = trials(stim)
            ordered = list(groups)
            image = np.array(list(main_rows.stimulus) + [k for k, g in ordered], dtype=str)
            concept = np.asarray(main_rows.concept, dtype=str)
            if subject == "01":
                data.update(image=image, concept=concept)
            elif not np.array_equal(image, data["image"]) or not np.array_equal(concept, data["concept"]):
                raise ValueError("Subject stimulus sets differ")
            means = np.stack([brain[g.index].mean(0) for _, g in ordered])
            combined = np.concatenate([brain[main_rows.index], means])
            for region in ("V1", "hV4"):
                region_ids = vox.loc[mask[region].astype(bool), "voxel_id"]
                columns = [pos[i] for i in region_ids]
                assert len(columns) > 0
                data[region+subject] = combined[:, columns]
                data[region+"_ids"+subject] = np.asarray(region_ids, dtype=np.int64)
                print(subject, region, data[region+subject].shape, flush=True)
    temp = output.with_suffix(".pending")
    with temp.open("wb") as dest:
        np.savez(dest, **data)
    temp.replace(output)


if __name__ == "__main__":
    main()
