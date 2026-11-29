"""Frozen ResNet18/34, ImageNet vs random, on the official THINGS-fMRI image split."""
import argparse
import csv
import hashlib
import io
import json
import os
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision import models, transforms


HERE = Path(__file__).resolve().parent
WEIGHTS = {
    "resnet18": "resnet18-f37072fd.pth",
    "resnet34": "resnet34-b627a593.pth",
}
SEEDS = [11, 22, 33]
ALPHAS = [1., 10., 100., 1000., 10000.]
SUBJECTS = ["01", "02", "03"]


def net(arch, seed, device):
    torch.manual_seed(seed if seed is not None else 0)
    model = getattr(models, arch)(weights=None)
    if seed is None:
        path = HERE / "weights" / WEIGHTS[arch]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if not digest.startswith(path.stem.split("-")[1]):
            raise ValueError(f"Incorrect weights: {path.name}")
        model.load_state_dict(torch.load(path, map_location="cpu"))
    model.fc = torch.nn.Identity()
    return model.eval().requires_grad_(False).to(device)


def split_indices(concepts):
    rng = np.random.default_rng(20261129)
    train, val = [], []
    for c in sorted(set(concepts)):
        rows = rng.permutation(np.flatnonzero(concepts == c))
        if len(rows) != 12:
            raise ValueError(f"Expected 12 main images in concept {c}")
        train.extend(rows[:10])
        val.extend(rows[10:])
    return np.sort(train), np.sort(val)


def match_images(names, source, password_file):
    # Decode once into 1.23 GiB of uint8 pixels, shared by all eight frozen CNNs.
    paths = {}
    required = set(names)
    if len(required) != len(names):
        raise ValueError("Repeated image keys")
    pixels = torch.empty((len(names), 3, 224, 224), dtype=torch.uint8)
    resize = transforms.Compose([transforms.Resize((224, 224)), transforms.PILToTensor()])
    archive = None
    try:
        if source.is_file():
            archive = zipfile.ZipFile(source)
            members = (p for p in archive.namelist() if not p.startswith("__MACOSX/"))
        else:
            members = (p for p in source.rglob("*") if p.is_file())
        for p in members:
            name = Path(p).name
            if name in required:
                if name in paths:
                    raise ValueError("Ambiguous original image: " + name)
                paths[name] = p
        missing = required - set(paths)
        if missing:
            raise ValueError(f"Missing {len(missing)} original stimuli, e.g. {sorted(missing)[:3]}")
        if archive and archive.getinfo(paths[names[0]]).flag_bits & 1:
            if not password_file:
                raise ValueError("Pass --access-file pointing to the original publisher password_images.txt")
            lines = password_file.read_text(encoding="utf-8-sig").splitlines()
            line, = [s for s in lines if s.lower().strip().startswith("password for images_things.zip:")]
            archive.setpassword(line.split(":", 1)[1].strip().encode())
        for i, name in enumerate(names):
            src = io.BytesIO(archive.read(paths[name])) if archive else paths[name]
            with Image.open(src) as im:
                pixels[i] = resize(im.convert("RGB"))
            if (i + 1) % 1000 == 0:
                print("Decoded", i + 1, "/",len(names), flush=True)
    finally:
        if archive:
            archive.close()
    return pixels


@torch.inference_mode()
def extract(pixels, network, device):
    result = []
    mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
    sd = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
    for images in pixels.split(32):
        batch = images.to(device=device, dtype=torch.float32).div_(255).sub_(mean).div_(sd)
        result.append(network(batch).cpu())
    features = torch.cat(result)
    if features.shape != (len(pixels), 512) or not torch.isfinite(features).all():
        raise ValueError("Invalid avgpool features")
    return features


def normalized_columns(values):
    centered = values - values.mean(0)
    norm = torch.linalg.vector_norm(centered, dim=0)
    return centered / torch.where(norm > 0, norm, torch.ones_like(norm)), norm > 0


def score(target, pred):
    yt, valid = normalized_columns(target)
    yp, _ = normalized_columns(pred)
    if not valid.any():
        raise ValueError("All target units are constant")
    return float(np.median((yt * yp).sum(0)[valid].numpy()))


def ridge(x, y, train, val, test):
    mu, sd = x[train].mean(0), x[train].std(0, unbiased=False)
    z = (x - mu) / torch.where(sd > 1e-12, sd, torch.ones_like(sd))
    ym = y[train].mean(0)
    a = z[train]
    # Symmetric primal ridge: the largest factorization is the LOC voxel count.
    vals, vec = torch.linalg.eigh(a.T @ a)
    vals = vals.clamp(min=0)
    b = vec.T @ (a.T @ (y[train] - ym))
    v = z[val] @ vec
    scores = [score(y[val], v @ (b / (vals[:, None] + alpha)) + ym) for alpha in ALPHAS]
    alpha = ALPHAS[int(np.argmax(scores))]
    pred = (z[test] @ vec) @ (b / (vals[:, None] + alpha)) + ym
    if not torch.isfinite(pred).all():
        raise ValueError("Nonfinite test predictions")
    return pred, alpha, max(scores)


def evaluate(x, y, split):
    train, val, test = split
    pred, alpha, val_r = ridge(x, y, train, val, test)
    truth, valid = normalized_columns(y[test])
    estimate, _ = normalized_columns(pred)
    truth, estimate = truth[:, valid], estimate[:, valid]
    rng = np.random.default_rng(612)
    def corr(p):
        return float(np.median((truth * p).sum(0).numpy()))
    observed = corr(estimate)
    null = [corr(estimate[rng.permutation(len(test))]) for _ in range(100)]
    return dict(r=observed, val_r=val_r, null_mean=float(np.mean(null)),
                null_q975=float(np.quantile(null, .975)), alpha=alpha,
                scored_units=int(valid.sum()), total_units=y.shape[1])


def save_table(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def summarize(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    summary = []
    for ax, direction in zip(axes, ["forward", "reverse"]):
        for j, arch in enumerate(WEIGHTS):
            for subject in SUBJECTS:
                cell = [r for r in rows if (r["direction"], r["arch"], r["subject"])
                        == (direction, arch, subject)]
                trained, = [r["r"] for r in cell if r["seed"] == "ImageNet"]
                random = float(np.mean([r["r"] for r in cell if r["seed"] != "ImageNet"]))
                summary.append(dict(subject=subject, arch=arch, direction=direction,
                                    random_mean=random, pretrained=trained, gain=trained-random))
                ax.plot([j * 2.5, j * 2.5 + 1], [random, trained], "o-",
                        color={"01":"#266b9a","02":"#bc5d24","03":"#408459"}[subject],
                        label=f"sub-{subject}" if j == 0 else None)
        ax.axhline(0, color="gray", lw=.7)
        ax.set_xticks([0, 1, 2.5, 3.5])
        ax.set_xticklabels(["R18\nrandom", "R18\ntrained", "R34\nrandom", "R34\ntrained"])
        ax.set_title("CNN to LOC" if direction == "forward" else "LOC to CNN")
        ax.set_ylabel("Median test Pearson r")
        ax.legend(fontsize=8)
    save_table(output / "pretraining_gain.csv", summary)
    fig.savefig(output / "alignment.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="synthetic inputs, no course results written")
    parser.add_argument("--loc", type=Path)
    parser.add_argument("--images", type=Path, help="original image folder or original ZIP")
    parser.add_argument("--access-file", type=Path, help="publisher instructions for encrypted original ZIP")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; select an NVIDIA PyTorch CUDA image")
    print("torch", torch.__version__, "torchvision", torchvision.__version__, "device",
          torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu", flush=True)
    if args.smoke:
        import matplotlib.pyplot
        torch.manual_seed(78)
        pixels = torch.randint(256, (24, 3, 224, 224), dtype=torch.uint8)
        x = torch.randn(90, 12)
        y = x @ torch.randn(12, 15)
        result = evaluate(x, y, (np.arange(60), np.arange(60, 70), np.arange(70, 90)))
        if result["r"] < .9:
            raise AssertionError(result)
        start = time.monotonic()
        for arch in WEIGHTS:
            for seed in [None, SEEDS[0]]:
                extract(pixels, net(arch, seed, args.device), args.device)
        print("SMOKE_OK. Synthetic data only. 4 small feature passes took",
              round(time.monotonic()-start, 1), "s.", flush=True)
        return
    if not all([args.loc, args.images, args.output]):
        parser.error("Formal run requires --loc, --images and --output")
    with np.load(args.loc, allow_pickle=False) as data:
        names, concepts = data["image"].tolist(), data["concept"]
        brain = {s: torch.from_numpy(data["s"+s]) for s in SUBJECTS}
    if (len(names) != 8740 or len(concepts) != 8640 or len(set(concepts)) != 720
            or any(b.ndim != 2 or b.shape[0] != len(names) or not torch.isfinite(b).all()
                   for b in brain.values())):
        raise ValueError("Unexpected compact LOC data")
    train, val = split_indices(concepts)
    test = np.arange(8640, 8740)
    args.output.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="alignment-", dir=args.output))
    print("Output:", out, flush=True)
    np.savez(out / "split.npz", train=train, validation=val, test=test, stimulus=np.asarray(names))
    pixels = match_images(names, args.images, args.access_file)
    rows = []
    for arch in WEIGHTS:
        for seed in [None] + SEEDS:
            features = extract(pixels, net(arch, seed, args.device), args.device)
            for subject, b in brain.items():
                for label, x, y in (("forward", features, b), ("reverse", b, features)):
                    scores = evaluate(x, y, (train, val, test))
                    rows.append(dict(arch=arch, seed="ImageNet" if seed is None else seed,
                                     subject=subject, direction=label, **scores))
            save_table(out / "scores.csv", rows)
            print("Completed", arch, seed, len(rows), "/ 48 rows", flush=True)
    summarize(rows, out)
    (out / "COMPLETE.json").write_text(json.dumps(dict(
        n_scores=len(rows), torch=str(torch.__version__), torchvision=str(torchvision.__version__),
        train=7200, validation=1440, test=100, test_repeats=12, random_seeds=SEEDS,
        alpha_grid=ALPHAS, permutations=100, device=args.device), indent=2), encoding="utf8")
    print("COMPLETE", out, flush=True)


if __name__ == "__main__":
    main()
