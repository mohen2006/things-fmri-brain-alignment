"""Fit masked and full reverse readouts for a common, frozen set of channel targets."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from prepare import fingerprint, PERCENTS, SUBJECTS, ROIS, MODELS
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "roi8"))
from run import RidgeDesign, STAGES, extract, network
from baseline import match_images, save_table


def evaluate(code, loc_path, roi_path, image_path, access, out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    torch.hub.set_dir(str(code))
    design = json.loads((code / "design.json").read_text())
    split_path = code / "baseline_split.npz"
    assert hashlib.sha256(split_path.read_bytes()).hexdigest() == design["split"]
    designs, sizes = {}, {}
    with np.load(loc_path) as loc, np.load(roi_path) as extra, np.load(split_path) as split, np.load(code / "masks.npz") as masks:
        names = loc["image"].tolist()
        assert names == extra["image"].tolist() == split["stimulus"].tolist()
        splits = [split[k] for k in ("train", "validation", "test")]
        assert [len(a) for a in splits] == [7200, 1440, 100]
        assert len(np.unique(np.concatenate(splits))) == len(names) == len(set(names))
        for roi in ROIS:
            for s in SUBJECTS:
                tag = f"{roi}_{s}"
                ids = loc["voxels"+s] if roi == "LOC" else extra[roi+"_ids"+s]
                y = torch.from_numpy(loc["s"+s] if roi == "LOC" else extra[roi+s])
                assert y.shape == (len(names), len(ids)) and fingerprint(ids) == design["ids"][tag]
                previous = np.arange(len(ids))
                for pct in PERCENTS:
                    keep = masks[f"{tag}_{pct}"]
                    assert np.array_equal(keep, np.unique(keep)) and np.isin(keep, previous).all()
                    assert len(keep) == (len(ids)*pct+99)//100
                    previous = keep
                    designs[roi,s,pct] = RidgeDesign(y[:,keep].contiguous(), splits)
                    sizes[roi,s,pct] = len(keep)
                del y
    pixels = match_images(names, image_path, access)
    rows = []
    # One permutation is sufficient here: only validation and unpermuted test r are reported.
    permutations = [np.random.default_rng(612).permutation(100)]
    for arch, model in MODELS.items():
        feats = extract(network(arch, None, "cuda"), arch, pixels, "cuda", False)
        for cfg in [r for r in design["stages"] if r["arch"] == arch]:
            roi, s, stage = cfg["roi"], cfg["subject"], cfg["stage"]
            target = feats[STAGES.index(stage)][0]
            for pct in PERCENTS:
                stats, _, _ = designs[roi,s,pct].evaluate(target, splits, permutations)
                if pct == 100:
                    assert abs(stats["r"] - cfg["original_test_r"]) < 0.0002, (cfg, stats)
                rows.append(dict(model=model, roi=roi, subject=s, stage=stage, retained_percent=pct,
                                 retained_voxels=sizes[roi,s,pct], channels=stats["n_target"],
                                 scored_channels=stats["n_scored"], alpha=stats["alpha"],
                                 validation_r=stats["val_r"], test_median_r=stats["r"],
                                 original_full_r=cfg["original_test_r"]))
        save_table(out / "reverse.csv", rows)
        print("PROGRESS", model, len(rows), "/ 216", flush=True)
    assert len(rows) == 216
    errors = [abs(r["test_median_r"]-r["original_full_r"]) for r in rows if r["retained_percent"]==100]
    complete = dict(rows=len(rows), full_reference_checks=len(errors), max_full_abs_error=max(errors),
                    split_sha256=design["split"], masks_sha256=hashlib.sha256((code/"masks.npz").read_bytes()).hexdigest(),
                    device=torch.cuda.get_device_name(0), torch=str(torch.__version__))
    (out/"COMPLETE.json").write_text(json.dumps(complete, indent=2))
    print("COMPLETE", complete, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("code", "loc", "rois", "images", "access", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    a = p.parse_args()
    evaluate(a.code, a.loc, a.rois, a.images, a.access, a.out)
