"""Brain-supervised visual adapters on THINGS-fMRI. See PROTOCOL.md before running."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

from baseline import ALPHAS, SEEDS, SUBJECTS, match_images, save_table


HERE = Path(__file__).resolve().parent
ROIS = ("V1", "hV4", "LOC")
METHODS = ("CE", "Li", "Lu", "Ours", "Ours-shuffled")
EPOCHS = 6
BATCH = 96


def scale_train(x, ix):
    tr = x[ix]
    sd = tr.std(0, unbiased=False)
    return (x - tr.mean(0)) / torch.where(sd > 1e-7, sd, torch.ones_like(sd))


def unit_rows(x):
    return F.normalize(x - x.mean(-1, keepdim=True), dim=-1, eps=1e-8)


def ranks(x):
    x = x.contiguous()
    s = x.sort(dim=-1).values
    left = torch.searchsorted(s, x)
    right = torch.searchsorted(s, x, right=True)
    return (left + right - 1).float() * 0.5


@torch.no_grad()
def image_features(names, images, access, device):
    weights = HERE / "checkpoints/resnet18-f37072fd.pth"
    assert hashlib.sha256(weights.read_bytes()).hexdigest().startswith("f37072fd")
    net = models.resnet18(weights=None)
    net.load_state_dict(torch.load(weights, map_location="cpu"))
    trunk = nn.Sequential(*list(net.children())[:7]).to(device).eval()
    pixels = match_images(names, images, access)
    mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
    sd = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
    result = []
    for batch in pixels.split(32):
        x = (batch.to(device).float() / 255 - mean) / sd
        h = trunk(x)
        assert tuple(h.shape[1:]) == (256, 14, 14)
        result.append(F.adaptive_avg_pool2d(h, 2).flatten(2).transpose(1, 2))
    return torch.cat(result).contiguous()


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Linear(256, 64)
        self.up = nn.Linear(64, 256)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.classifier = nn.Linear(256, 720)

    def features(self, x):
        return (x + self.up(F.relu(self.down(x)))).mean(1)


def li_reg(f, y, tri):
    def geom(x):
        v = F.normalize(x - x.mean(0), dim=1, eps=1e-8)
        return (v @ v.T)[tri[0], tri[1]].clamp(-.9999, .9999).atanh()
    return F.mse_loss(geom(f), geom(y))


def lu_reg(pred, y, yrank):
    smooth = unit_rows(pred)
    hard = unit_rows(ranks(pred.detach()))
    ranked = smooth + (hard - smooth).detach()
    matched = (ranked * yrank).sum(1)
    # Sum of all off-diagonal correlations without materializing the B x B matrix.
    mismatched = (ranked.sum(0) @ yrank.sum(0) - matched.sum()) / (len(y) * (len(y) - 1))
    return F.mse_loss(pred, y) + 1 - matched.mean() + mismatched


def reverse_reg(f, y):
    sf, qf = f.chunk(2)
    sy, qy = y.chunk(2)
    center = sy.mean(0)
    sy = sy - center
    qy = qy - center
    gram = (sy @ sy.T) / sy.shape[1]
    gram.diagonal().add_(.1)
    cross = (qy @ sy.T) / sy.shape[1]
    pred = cross @ torch.linalg.solve(gram, sf - sf.mean(0)) + sf.mean(0)
    return 1 - (unit_rows(pred.T) * unit_rows(qf.T)).sum(1).mean()


def derangement(train, labels, seed):
    rng = np.random.default_rng(seed + 20261129)
    index = np.arange(len(labels))
    for k in np.unique(labels[train]):
        rows = rng.permutation(train[labels[train] == k])
        assert len(rows) >= 2
        index[rows] = np.roll(rows, 1)
    assert np.all(index[train] != train) and np.array_equal(labels[train], labels[index[train]])
    return index


class Readout:
    """A new ridge regression; holdout-subject training responses calibrate its weights."""
    def __init__(self, x, split):
        tr, va, te = split
        z = scale_train(x, tr)
        gram = z[tr].T @ z[tr]
        eig, v = torch.linalg.eigh(gram.cpu())
        eig, v = eig.to(x.device), v.to(x.device)
        self.eig = eig.clamp_min(0)[:, None]
        self.left = v.T @ z[tr].T
        self.val, self.test = z[va] @ v, z[te] @ v

    def score(self, y, split):
        tr, va, te = split
        ytr = y[tr]
        beta = self.left @ (ytr - ytr.mean(0))
        def score_set(mat, truth, a):
            pred = mat @ (beta / (self.eig + a))
            valid = truth.std(0, unbiased=False) > 0
            r = (unit_rows(pred.T) * unit_rows(truth.T)).sum(1)[valid]
            return float(np.median(r.detach().cpu().numpy()))
        vals = [score_set(self.val, y[va], a) for a in ALPHAS]
        k = int(np.argmax(vals))
        return score_set(self.test, y[te], ALPHAS[k]), ALPHAS[k]


def rsa_vec(x):
    x = unit_rows(x)
    ij = torch.triu_indices(len(x), len(x), 1, device=x.device)
    return unit_rows(ranks((1 - x @ x.T)[ij[0], ij[1]][None, :]))[0]


def fit(method, seed, subjects, x, y, train, labels, neural, neural_ranks, shuffled, curves, held):
    torch.manual_seed(seed)
    model = Adapter().to(x.device)
    use_heads = method in ("Lu", "Ours", "Ours-shuffled")
    heads = nn.ModuleList([nn.Linear(256, neural[s].shape[1]) for s in subjects] if use_heads else []).to(x.device)
    opt = torch.optim.AdamW([*model.parameters(), *heads.parameters()], lr=.001, weight_decay=.01)
    rng = np.random.default_rng(seed)
    tri = torch.triu_indices(BATCH, BATCH, 1, device=x.device)
    for epoch in range(EPOCHS):
        sums = torch.zeros(3, device=x.device)
        for ids in rng.permutation(train).reshape(-1, BATCH):
            ix = torch.as_tensor(ids, device=x.device)
            f = model.features(x[ix])
            ce = F.cross_entropy(model.classifier(f), y[ix])
            forward = f.new_zeros(())
            reverse = f.new_zeros(())
            for i, s in enumerate(subjects):
                target = neural[s][ix]
                if method == "Li":
                    forward = forward + li_reg(f, target, tri) / len(subjects)
                elif use_heads:
                    forward = forward + lu_reg(heads[i](f), target, neural_ranks[s][ix]) / len(subjects)
                if method.startswith("Ours"):
                    rev_target = neural[s][shuffled[ix]] if method == "Ours-shuffled" else target
                    reverse = reverse + reverse_reg(f, rev_target) / len(subjects)
            loss = ce + forward + reverse
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sums += torch.stack([ce, forward, reverse]).detach()
        ce, fwd, rev = (sums / (len(train) // BATCH)).tolist()
        if not np.all(np.isfinite([ce, fwd, rev])):
            raise FloatingPointError((method, seed, epoch))
        curves.append(dict(method=method, seed=seed, held=held, epoch=epoch+1, CE=ce, forward=fwd, reverse=rev))
    assert model.up.weight.norm() > 0
    return model.eval()


def main(args):
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.monotonic()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out / "weights").mkdir()
    brain = {}
    with np.load(HERE/"baseline_split.npz") as sp, np.load(args.loc) as loc, np.load(args.rois) as extra, np.load(HERE/"labels.npz") as lbl:
        names = sp["stimulus"].tolist()
        assert np.array_equal(names, loc["image"]) and np.array_equal(names, extra["image"]) and np.array_equal(names, lbl["stimulus"])
        train, val, test = [sp[k] for k in ("train","validation","test")]
        assert (len(train),len(val),len(test)) == (7200,1440,100)
        assert len(np.unique(np.r_[train,val,test])) == len(names) == 8740
        labels = lbl["labels"]
        assert np.all(np.bincount(labels[train]) == 10) and len(np.unique(labels[train])) == 720
        for roi in ROIS:
            for s in SUBJECTS:
                brain[roi,s] = torch.as_tensor(loc["s"+s] if roi == "LOC" else extra[roi+s], device=device).float()
    split = [torch.tensor(ids, device=device) for ids in (train,val,test)]
    y = torch.tensor(labels, device=device, dtype=torch.long)
    x = image_features(names, args.images, args.access_file, device)
    assert x.shape == (8740,4,256) and x.isfinite().all()
    neural = {s:scale_train(brain["hV4",s], split[0]) for s in SUBJECTS}
    neural_ranks = {s:unit_rows(ranks(target)) for s,target in neural.items()}
    print("PROGRESS extracted all 8740 original images", flush=True)
    reverse_readouts = {k:Readout(Y,split) for k,Y in brain.items()}
    brain_rsa = {k:rsa_vec(Y[split[2]]) for k,Y in brain.items()}
    print("PROGRESS calibrated 9 brain input designs", flush=True)
    scores, curves = [], []

    @torch.no_grad()
    def evaluate(model, method, seed, heldouts):
        f = model.features(x) if model is not None else x.mean(1)
        design = Readout(f, split)
        fv = rsa_vec(f[split[2]])
        centered = f[split[2]] - f[split[2]].mean(0)
        power = torch.linalg.svdvals(centered.cpu()).square()
        p = power / power.sum()
        effective_rank = float(torch.exp(-torch.sum(p * p.clamp_min(1e-16).log())))
        acc = {}
        for nm, ix in zip(("val","test"), split[1:]):
            if model is None:
                acc[nm+"_top1"], acc[nm+"_top5"] = "", ""
            else:
                top = model.classifier(f[ix]).topk(5,dim=1).indices == y[ix,None]
                acc[nm+"_top1"], acc[nm+"_top5"] = float(top[:,0].float().mean()), float(top.any(1).float().mean())
        for held in heldouts:
            for roi in ROIS:
                key = (roi,held)
                enc, a = design.score(brain[key], split)
                dec, b = reverse_readouts[key].score(f, split)
                rsa = float(fv @ brain_rsa[key])
                assert np.all(np.isfinite([rsa,enc,dec,effective_rank]))
                scores.append(dict(method=method,seed=seed,held=held,roi=roi,encoding=enc,decoding=dec,rsa=rsa,alpha_enc=a,alpha_dec=b,effective_rank=effective_rank,**acc))
        save_table(out/"scores.csv", scores)

    evaluate(None,"Frozen",0,SUBJECTS)
    for seed in SEEDS:
        shuffled = torch.tensor(derangement(train, labels, seed), device=device)
        for method in METHODS:
            for held in (["all"] if method == "CE" else SUBJECTS):
                teachers = [] if held == "all" else [s for s in SUBJECTS if s != held]
                model = fit(method, seed, teachers, x, y, train, labels, neural, neural_ranks, shuffled, curves, held)
                torch.save({k:v.cpu() for k,v in model.state_dict().items()}, out/"weights"/f"{method}_{seed}_{held}.pt")
                evaluate(model, method, seed, SUBJECTS if held == "all" else [held])
                save_table(out/"curves.csv",curves)
                print("PROGRESS",method,seed,held,"scores",len(scores),"seconds",round(time.monotonic()-start), flush=True)
    assert len(scores)==144 and len(curves)==39*EPOCHS
    with (out/"COMPLETE.json").open("w", encoding="utf-8") as h:
        json.dump(dict(fits=39,rows=len(scores),seeds=SEEDS,epochs=EPOCHS,seconds=time.monotonic()-start,
                       device=str(device),gpu=torch.cuda.get_device_name() if device.type=="cuda" else None,
                       torch=str(torch.__version__)),h,indent=2)
    print("COMPLETE",len(scores), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("loc","rois","images","access-file","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(parser.parse_args())
