"""Build shared voxel masks from the original held-out validation scores only."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


MODELS = dict(alexnet="AlexNet", vgg16="VGG-16", resnet18="ResNet-18",
              densenet121="DenseNet-121", mobilenet_v2="MobileNetV2",
              vit_b_32="ViT-B/32", swin_t="Swin-T", maxvit_t="MaxViT-T")
ROIS = ("V1", "hV4", "LOC")
SUBJECTS = ("01", "02", "03")
PERCENTS = (100, 50, 25)


def fingerprint(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def prepare(result_zip, table_zip, output):
    output.mkdir(exist_ok=True, parents=True)
    with ZipFile(table_zip) as tables:
        selected = {(r["model"], r["roi"], r["subject"], r["direction"]): r
                    for r in csv.DictReader(io.TextIOWrapper(tables.open("validation_selected.csv"), encoding="utf-8-sig"))
                    if (r["seed"], r["readout"]) == ("ImageNet", "native")}
    assert len(selected) == 144
    columns, stages, counts, forward = {}, [], {}, []
    rng = np.random.default_rng(43)
    with ZipFile(result_zip) as result:
        split_digest = hashlib.sha256(result.read("baseline_split.npz")).hexdigest()
        with np.load(io.BytesIO(result.read("voxel_scores.npz"))) as scores:
            for roi in ROIS:
                for subject in SUBJECTS:
                    key = f"{roi}_{subject}"
                    ids = scores[key + "_ids"]
                    counts[key] = fingerprint(ids)
                    val, test = [], []
                    for arch, model in MODELS.items():
                        f = selected[model, roi, subject, "forward"]
                        b = selected[model, roi, subject, "reverse"]
                        stem = f"{arch}_{roi}_{subject}_native_{f['stage']}"
                        val.append(scores[stem + "_val"])
                        test.append(scores[stem + "_test"])
                        assert abs(np.nanmedian(test[-1]) - float(f["test_r"])) < 1e-6
                        stages.append(dict(arch=arch, model=model, roi=roi, subject=subject,
                                           stage=b["stage"], original_test_r=float(b["test_r"])))
                    validation = np.stack(val).astype(np.float64)
                    assert np.isfinite(validation).all() and len(ids) == len(np.unique(ids))
                    ranked = np.lexsort((ids, -validation.mean(axis=0)))
                    test = np.stack(test)
                    assert np.isfinite(test).all()
                    for pct in PERCENTS:
                        n = (len(ids) * pct + 99) // 100
                        keep = np.sort(ranked[:n])
                        columns[f"{key}_{pct}"] = keep
                        values = np.median(test[:, keep], axis=1)
                        random_r = values
                        if pct < 100:
                            random_r = np.mean([np.median(test[:, rng.choice(len(ids), n, replace=False)], axis=1)
                                                for _ in range(200)], axis=0)
                        for model, obs, rand in zip(MODELS.values(), values, random_r):
                            forward.append(dict(model=model, roi=roi, subject=subject, retained_percent=pct,
                                                roi_voxels=len(ids), retained_voxels=n, scored_voxels=n,
                                                test_median_r=float(obs), random_mask_mean_r=float(rand)))
    with (output / "forward.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(forward[0]))
        writer.writeheader()
        writer.writerows(forward)
    np.savez_compressed(output / "masks.npz", **columns)
    (output / "design.json").write_text(json.dumps(dict(split=split_digest, ids=counts, stages=stages)), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("result_zip", "table_zip", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    prepare(a.result_zip, a.table_zip, a.output)
