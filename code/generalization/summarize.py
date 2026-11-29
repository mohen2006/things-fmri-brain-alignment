"""Check the course archive and summarize paired seeds, draws and participants."""
import argparse
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def summarize(archive, labels_path, out):
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z, np.load(labels_path) as meta:
        assert z.testzip() is None
        scores = pd.read_csv(z.open("scores.csv"), dtype={"held": str})
        curves = pd.read_csv(z.open("curves.csv"), dtype={"held": str})
        rel = pd.read_csv(z.open("reliability.csv"), dtype={"subject": str})
        labels = meta["labels"]
        keys = ["condition", "held", "draw", "seed", "method"]
        expected = set(product(["seen", "unseen"], ["01", "02", "03"], [101, 202, 303],
                               [11, 22, 33], ["Lu", "Ours", "Ours-shuffled"]))
        assert set(scores[keys].itertuples(index=False, name=None)) == expected and len(scores) == 162
        groups = curves.groupby(keys)
        assert len(groups) == 162 and groups.epoch.apply(lambda x: set(x) == set(range(1,7))).all()
        assert len(curves) == 972 and np.isfinite(curves[["CE", "forward", "reverse"]]).all().all()
        with np.load(z.open("category_splits.npz")) as splits:
            test = splits["test"]
            for draw in (101, 202, 303):
                category_sets = []
                for cond in ("seen", "unseen"):
                    pre = f"{cond}_{draw}_"
                    tr, va, cats = [splits[pre+k] for k in ("train", "validation", "categories")]
                    category_sets.append(set(cats))
                    assert (len(tr),len(va),len(test)) == (4800,960,100)
                    assert len(set(np.r_[tr,va,test])) == 5860
                    assert set(labels[tr]) == set(labels[va]) == set(cats)
                    assert len(set(labels[test]) & set(cats)) == (100 if cond == "seen" else 0)
                assert len(set.intersection(*category_sets)) == 380
        assert set(zip(rel.subject, rel.roi)) == set(product(["01","02","03"],["V1","hV4","LOC"]))
        if "reliability_voxels.npz" in z.namelist():
            with np.load(z.open("reliability_voxels.npz")) as vox:
                for row in rel.itertuples():
                    r = vox[row.roi + row.subject]
                    assert len(r) == row.valid and np.all(np.abs(r) <= 1)
                    assert np.allclose(np.quantile(r,[.25,.5,.75]),[row.q1,row.median_r,row.q3])
        else:
            assert "PUBLIC_ARCHIVE.txt" in z.namelist()
            assert (rel.q1 <= rel.median_r).all() and (rel.median_r <= rel.q3).all()
    metrics = ["encoding", "decoding", "rsa", "effective_rank"]
    assert np.isfinite(scores[metrics]).all().all()
    sub = scores.groupby(["condition","held","method"])[metrics].mean()
    group = sub.groupby(["condition","method"]).mean()
    paired = []
    idx = ["condition","held","draw","seed"]
    for reference in ("Lu","Ours-shuffled"):
        other = scores[scores.method.eq(reference)].set_index(idx)[metrics]
        delta = scores[scores.method.eq("Ours")].set_index(idx)[metrics] - other
        paired.append(delta.assign(reference=reference).reset_index())
    paired = pd.concat(paired)
    for df, name in [(sub.reset_index(),"subject_means"),(group.reset_index(),"group_means"),
                     (paired,"paired_differences"),(rel,"reliability")]:
        df.to_csv(out / (name + ".csv"), index=False)
    print(group.round(5).to_string())
    print(paired.groupby(["condition","reference","held"]).decoding.mean().round(5).to_string())
    print(rel.pivot(index="subject", columns="roi", values="median_r").round(5).to_string())


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("archive","labels","out"):
        p.add_argument(key, type=Path)
    a=p.parse_args()
    summarize(a.archive, a.labels, a.out)
