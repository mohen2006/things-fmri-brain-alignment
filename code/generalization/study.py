"""Matched category-exposure experiment and within-subject repeat reliability."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if (HERE.parent / "training" / "train.py").exists() and not (HERE / "train.py").exists():
    sys.path.insert(0, str(HERE.parent / "training"))
import train as t

DRAWS = (101, 202, 303)
METHODS = ("Lu", "Ours", "Ours-shuffled")


def conditions(labels, train, val, test, draw):
    exposed = np.unique(labels[test])
    others = np.setdiff1d(np.unique(labels[train]), exposed)
    assert len(exposed) == 100 and len(others) == 620
    perm = np.random.default_rng(draw).permutation(others)
    for condition, extra in (("seen", exposed), ("unseen", perm[380:480])):
        categories = np.sort(np.r_[perm[:380], extra])
        tr = train[np.isin(labels[train], categories)]
        va = val[np.isin(labels[val], categories)]
        assert (len(tr), len(va), len(test)) == (4800, 960, 100)
        assert len(np.unique(np.r_[tr, va, test])) == 5860
        for ix, count in ((tr, 10), (va, 2)):
            keys, counts = np.unique(labels[ix], return_counts=True)
            assert np.array_equal(keys, categories) and np.all(counts == count)
            assert np.isin(exposed, keys).sum() == (100 if condition == "seen" else 0)
        yield condition, categories, tr, va


def reliability(repeats, names, test, loc, rois, out):
    rows, vectors = [], {}
    with np.load(repeats) as rep:
        assert np.array_equal(rep["stimulus"], names[test]) and np.array_equal(rep["sessions"], np.arange(1, 13))
        for sub in t.SUBJECTS:
            for roi in t.ROIS:
                key = roi + sub
                y = rep[key]
                ids = rep[roi + "_ids" + sub]
                ref = loc["s" + sub] if roi == "LOC" else rois[key]
                expected_ids = loc["voxels" + sub] if roi == "LOC" else rois[roi + "_ids" + sub]
                assert np.array_equal(ids, expected_ids) and y.shape == (12, 100, len(ids))
                assert np.isfinite(y).all() and np.allclose(y.mean(0), ref[test], rtol=.0001, atol=.0003)
                odd = y[::2].mean(axis=0, dtype=np.float64)
                even = y[1::2].mean(axis=0, dtype=np.float64)
                odd -= odd.mean(0)
                even -= even.mean(0)
                denom = np.linalg.norm(odd, axis=0) * np.linalg.norm(even, axis=0)
                valid = denom > 0
                corr = (odd[:, valid] * even[:, valid]).sum(0) / denom[valid]
                assert len(corr) and np.isfinite(corr).all()
                q1, median, q3 = np.quantile(corr, [.25, .5, .75])
                rows.append(dict(subject=sub, roi=roi, voxels=len(ids), valid=len(corr), q1=q1,
                                 median_r=median, q3=q3, positive_fraction=np.mean(corr > 0)))
                vectors[key] = corr
                vectors[roi + "_ids" + sub] = ids[valid]
    t.save_table(out / "reliability.csv", rows)
    np.savez_compressed(out / "reliability_voxels.npz", **vectors)


def main(args):
    started = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with np.load(t.HERE / "baseline_split.npz") as sp, np.load(t.HERE / "labels.npz") as lbl:
        names, labels = sp["stimulus"], lbl["labels"]
        train, val, test = (sp[k] for k in ("train", "validation", "test"))
        assert np.array_equal(names, lbl["stimulus"])
    with np.load(args.loc) as loc, np.load(args.rois) as rois:
        assert np.array_equal(names, loc["image"]) and np.array_equal(names, rois["image"])
        reliability(args.repeats, names, test, loc, rois, args.out)
        brain = {s: torch.as_tensor(rois["hV4"+s], device=device).float() for s in t.SUBJECTS}
    print("PROGRESS verified repeat means and calculated nine ROI reliability profiles", flush=True)
    x = t.image_features(names.tolist(), args.images, args.access_file, device)
    assert x.shape == (8740, 4, 256) and x.isfinite().all()
    targets = torch.as_tensor(labels, dtype=torch.long, device=device)
    te = torch.as_tensor(test, device=device)
    rsa_brain = {s: t.rsa_vec(b[te]) for s, b in brain.items()}
    scores, curves, splits = [], [], {"test": test}
    for draw in DRAWS:
        for cond, cats, tr, va in conditions(labels, train, val, test, draw):
            prefix = f"{cond}_{draw}_"
            for nm, arr in (("categories", cats), ("train", tr), ("validation", va)):
                splits[prefix + nm] = arr
            split = [torch.as_tensor(ix, device=device) for ix in (tr, va, test)]
            calibration = {s: t.Readout(b, split) for s, b in brain.items()}
            neural = {s: t.scale_train(b, split[0]) for s, b in brain.items()}
            ranked = {s: t.unit_rows(t.ranks(b)) for s, b in neural.items()}
            for seed in t.SEEDS:
                shuffle = torch.as_tensor(t.derangement(tr, labels, seed), device=device)
                for held in t.SUBJECTS:
                    teachers = [s for s in t.SUBJECTS if s != held]
                    for method in METHODS:
                        batch_curves = []
                        model = t.fit(method, seed, teachers, x, targets, tr, labels, neural, ranked,
                                      shuffle, batch_curves, held)
                        curves.extend(dict(draw=draw, condition=cond, **r) for r in batch_curves)
                        with torch.no_grad():
                            f = model.features(x)
                            enc, a = t.Readout(f, split).score(brain[held], split)
                            dec, b = calibration[held].score(f, split)
                            rsa = float(t.rsa_vec(f[te]) @ rsa_brain[held])
                            power = torch.linalg.svdvals((f[te] - f[te].mean(0)).cpu()).square()
                            p = power / power.sum()
                            rank = float(torch.exp(-(p * p.clamp_min(1e-16).log()).sum()))
                            assert np.isfinite([enc, dec, rsa, rank]).all()
                        scores.append(dict(draw=draw, condition=cond, seed=seed, held=held, roi="hV4",
                                           method=method, encoding=enc, decoding=dec, rsa=rsa,
                                           effective_rank=rank, alpha_enc=a, alpha_dec=b))
                t.save_table(args.out / "scores.csv", scores)
                t.save_table(args.out / "curves.csv", curves)
                print("PROGRESS", draw, cond, seed, len(scores), "fits", round(time.monotonic()-started), flush=True)
    assert len(scores) == 162 and len(curves) == 972
    np.savez_compressed(args.out / "category_splits.npz", **splits)
    metadata = dict(fits=len(scores), epochs=t.EPOCHS, draws=DRAWS, seeds=t.SEEDS, n_subjects=3,
                    n_test=100, n_train=4800, n_val=960, reliability_rows=9, torch=str(torch.__version__),
                    device=str(device), gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
                    seconds=time.monotonic()-started)
    (args.out / "COMPLETE.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("COMPLETE", metadata, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("loc", "rois", "images", "access-file", "repeats", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(parser.parse_args())
