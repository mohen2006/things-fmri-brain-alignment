"""Check all per-participant contrasts and tabulate Table 6 from the archived course results."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile


def summarize(forward_file, reverse_zip, out_dir):
    with forward_file.open(encoding="utf-8-sig", newline="") as stream:
        forward = list(csv.DictReader(stream))
    with ZipFile(reverse_zip) as z:
        assert z.testzip() is None
        meta = json.loads(z.read("COMPLETE.json"))
        reverse = list(csv.DictReader(io.TextIOWrapper(z.open("reverse.csv"), encoding="utf-8-sig")))
    assert len(reverse) == len(forward) == meta["rows"] == 216 and meta["full_reference_checks"] == 72
    idx = lambda r: (r["model"], r["roi"], r["subject"], int(r["retained_percent"]))
    f = {idx(r): r for r in forward}
    b = {idx(r): r for r in reverse}
    assert len(f) == len(b) == 216 and f.keys() == b.keys()
    rows = []
    for key, r in b.items():
        model, roi, subject, pct = key
        full_key = model, roi, subject, 100
        assert all(r[k] == b[full_key][k] for k in ("stage", "channels", "scored_channels", "original_full_r"))
        assert r["retained_voxels"] == f[key]["retained_voxels"]
        assert float(r["alpha"]) in (1, 10, 100, 1000, 10000)
        record = dict(model=model, roi=roi, subject=subject, retained_percent=pct,
                      retained_voxels=r["retained_voxels"], reverse_stage=r["stage"],
                      reverse_channels=r["scored_channels"], reverse_alpha=r["alpha"])
        for direction, source in (("forward", f), ("reverse", b)):
            score = float(source[key]["test_median_r"])
            record[direction+"_r"] = score
            record[direction+"_delta"] = score-float(source[full_key]["test_median_r"])
            assert -1 <= score <= 1
        rows.append(record)
    discrepancies = [abs(float(r["test_median_r"])-float(r["original_full_r"])) for r in reverse if r["retained_percent"]=="100"]
    assert max(discrepancies) == meta["max_full_abs_error"] < 0.0002
    groups = []
    for roi in ("V1","hV4","LOC"):
        for pct in (100,50,25):
            part = [r for r in rows if (r["roi"],r["retained_percent"]) == (roi,pct)]
            assert len(part) == 24 and len({(r["model"],r["subject"]) for r in part}) == 24
            summary = dict(roi=roi, retained_percent=pct, pairs=len(part))
            for direction in ("forward","reverse"):
                summary[direction+"_r"] = mean(r[direction+"_r"] for r in part)
                summary[direction+"_delta"] = mean(r[direction+"_delta"] for r in part)
                summary[direction+"_higher"] = sum(r[direction+"_delta"] > 0 for r in part)
            groups.append(summary)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, values in (("paired.csv",rows), ("group_means.csv",groups)):
        with (out_dir/name).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    print("Course result SHA256", hashlib.sha256(reverse_zip.read_bytes()).hexdigest(), "max baseline error", max(discrepancies))
    for r in groups:
        print(r["roi"], r["retained_percent"], *(f"{r[k]:.4f}" for k in ("forward_r","reverse_r","reverse_delta")), r["reverse_higher"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("forward_file","reverse_zip","out_dir"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    summarize(a.forward_file, a.reverse_zip, a.out_dir)
