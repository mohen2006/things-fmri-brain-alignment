"""Held-out bilateral V1, hV4 and LOC encoding and decoding, for eight frozen networks."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
import torchvision
from torchvision import models
from baseline import ALPHAS, SEEDS, SUBJECTS, match_images, normalized_columns, save_table

HERE = Path(__file__).resolve().parent
STAGES = ("early", "middle", "late")
ROIS = ("V1", "hV4", "LOC")
WEIGHTS = {"resnet18":"ResNet18_Weights","densenet121":"DenseNet121_Weights","mobilenet_v2":"MobileNet_V2_Weights",
           "vit_b_32":"ViT_B_32_Weights","swin_t":"Swin_T_Weights","maxvit_t":"MaxVit_T_Weights"}
# Torchvision paths, channels and grid sides, in early-to-late order.
TAPS = {
    "alexnet": (["features.1","features.7","features.11"], [64,384,256], [55,13,13]),
    "vgg16": (["features.3","features.15","features.29"], [64,256,512], [224,56,14]),
    "resnet18": (["layer1","layer3","layer4"], [64,256,512], [56,14,7]),
    "densenet121": (["features.transition1.relu","features.transition3.relu","features.norm5"], [256,1024,1024], [56,14,7]),
    "mobilenet_v2": (["features.6","features.13","features.18"], [32,96,1280], [28,14,7]),
    "vit_b_32": (["encoder.layers.encoder_layer_2","encoder.layers.encoder_layer_5","encoder.layers.encoder_layer_11"], [768]*3, [7]*3),
    "swin_t": (["features.1","features.5","norm"], [96,384,768], [56,14,7]),
    "maxvit_t": (["blocks.0","blocks.2","blocks.3"], [64,256,512], [56,14,7]),
}


def network(arch, seed, device):
    torch.manual_seed(0 if seed is None else seed)
    ctor = getattr(models,arch)
    if arch in ("alexnet","vgg16"):
        net = ctor(weights=None)
        net.classifier = torch.nn.Identity()
        if seed is None:
            state = torch.load(HERE/"checkpoints"/(arch+"_features.pth"),map_location="cpu")
            net.load_state_dict(state,strict=True)
    else:
        weights = getattr(models,WEIGHTS[arch]).IMAGENET1K_V1 if seed is None else None
        net = ctor(weights=weights)
    return net.requires_grad_(False).eval().to(device)


@torch.inference_mode()
def extract(net, arch, pixels, device, spatial):
    paths, channels, grids = TAPS[arch]
    global_features = [[] for _ in STAGES]
    grid_features = [[] for _ in STAGES]
    def capture(i):
        def hook(module, args, raw):
            x = raw
            if arch=="vit_b_32":
                assert x.shape[1]==50
                x=x[:,1:].transpose(1,2).reshape(len(x),channels[i],7,7)
            elif arch=="swin_t":
                x=x.permute(0,3,1,2)
            elif arch=="densenet121" and i==2:
                x=x.relu()
            assert list(x.shape[1:])==[channels[i],grids[i],grids[i]], (arch,paths[i],x.shape)
            global_features[i].append(x.mean((2,3)).cpu())
            if spatial:
                grid_features[i].append(F.adaptive_avg_pool2d(x,2).flatten(1).cpu())
        return hook
    hooks=[net.get_submodule(path).register_forward_hook(capture(i)) for i,path in enumerate(paths)]
    avg=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    try:
        for batch in pixels.split(16 if arch in ("vgg16","maxvit_t") else 32):
            x=batch.to(device=device,dtype=torch.float32).div_(255).sub_(avg).div_(std)
            if arch in ("alexnet","vgg16"):
                net.features(x)
            else:
                net(x)
    finally:
        for h in hooks:
            h.remove()
    return [(torch.cat(g),torch.cat(s) if s else None) for g,s in zip(global_features,grid_features)]


def compact(x, train, device):
    # Independent, repeatable training-only PCA for each pooled feature representation.
    x=x.to(device)
    tr=x[train]
    sd=tr.std(0,unbiased=False)
    z=(x-tr.mean(0))/torch.where(sd>0,sd,torch.ones_like(sd))
    torch.manual_seed(20261129)
    _,_,v=torch.pca_lowrank(z[train],q=min(64,z.shape[1]),center=False,niter=4)
    result=(z @ v[:,:32]).cpu()
    assert result.shape==(len(x),32) and torch.isfinite(result).all()
    return result


class RidgeDesign:
    """Reuse the same eigensystem for response matrices sharing an input."""
    def __init__(self,x,splits):
        train,val,test=splits
        tr=x[train]
        sd=tr.std(0,unbiased=False)
        z=(x-tr.mean(0))/torch.where(sd>1e-12,sd,torch.ones_like(sd))
        tr=z[train]
        eig,v=torch.linalg.eigh(tr.T@tr)
        self.eig=eig.clamp_min(0)[:,None]
        self.left=v.T @ tr.T
        self.val=z[val]@v
        self.test=z[test]@v

    def evaluate(self,y,splits,permutations):
        train,val,test=splits
        tr=y[train]
        mu=tr.mean(0)
        beta=self.left @ (tr-mu)
        truth,valid=normalized_columns(y[val])
        vv=[]
        for a in ALPHAS:
            est,_=normalized_columns(self.val @ (beta/(self.eig+a))+mu)
            vv.append((truth*est).sum(0))
        vals=[float(np.median(v[valid].numpy())) for v in vv]
        k=int(np.argmax(vals))
        truth,valid_test=normalized_columns(y[test])
        est,_=normalized_columns(self.test @ (beta/(self.eig+ALPHAS[k]))+mu)
        rs=(truth*est).sum(0)
        truth=truth[:,valid_test].numpy()
        est=est[:,valid_test].numpy()
        observed=float(np.median(rs[valid_test].numpy()))
        null=[np.median(np.sum(truth*est[p],axis=0)) for p in permutations]
        scores=dict(r=observed,val_r=vals[k],alpha=ALPHAS[k],n_scored=int(valid_test.sum()),
                    n_target=y.shape[1],null_q975=float(np.quantile(null,.975)))
        assert all(np.isfinite(list(scores.values())))
        return scores,vv[k].masked_fill(~valid,float("-inf")).numpy(),rs.masked_fill(~valid_test,float("nan")).numpy()


def run(args):
    device=args.device
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=torch.backends.cuda.matmul.allow_tf32=False
    torch.hub.set_dir(str(HERE))
    if args.smoke:
        pix=torch.randint(256,(2,3,224,224),dtype=torch.uint8)
        for arch in TAPS:
            data=extract(network(arch,None,device),arch,pix,device,True)
            assert all(torch.isfinite(t).all() for pair in data for t in pair)
            print("SMOKE",arch,flush=True)
        return
    tic=time.monotonic()
    out=args.out
    out.mkdir(exist_ok=False,parents=True)
    with np.load(args.loc) as loc, np.load(args.rois) as extra, np.load(HERE/"baseline_split.npz") as split:
        names=loc["image"].tolist()
        assert np.array_equal(names,extra["image"]) and np.array_equal(names,split["stimulus"])
        assert np.array_equal(loc["concept"],extra["concept"])
        splits=[split[k] for k in ("train","validation","test")]
        assert [len(i) for i in splits]==[7200,1440,100]
        targets={(roi,s):torch.from_numpy(loc["s"+s] if roi=="LOC" else extra[roi+s]).contiguous()
                 for roi in ROIS for s in SUBJECTS}
        voxel_ids={roi+"_"+s+"_ids":(loc["voxels"+s] if roi=="LOC" else extra[roi+"_ids"+s])
                   for roi in ROIS for s in SUBJECTS}
        for (roi,s),y in targets.items():
            ids=voxel_ids[roi+"_"+s+"_ids"]
            assert len(np.unique(ids))==len(ids)==y.shape[1] and len(y)==len(names)
    pixels=match_images(names,args.images,args.access_file)
    rng=np.random.default_rng(612)
    permutations=[rng.permutation(100) for _ in range(100)]
    rev_designs={k:RidgeDesign(y,splits) for k,y in targets.items()}
    rows,by_voxel=[],voxel_ids.copy()
    for arch in TAPS:
        for seed in [None]+SEEDS:
            features=extract(network(arch,seed,device),arch,pixels,device,seed is None)
            for i,(global_x,spatial_x) in enumerate(features):
                readouts=[("native",global_x)]
                if seed is None:
                    readouts.extend([("global32",compact(global_x,splits[0],device)),
                                     ("spatial32",compact(spatial_x,splits[0],device))])
                for readout,x in readouts:
                    design=RidgeDesign(x,splits)
                    for key,y in targets.items():
                        roi,s=key
                        tag=dict(arch=arch,stage=STAGES[i],node=TAPS[arch][0][i],roi=roi,subject=s,
                                 seed="ImageNet" if seed is None else seed,readout=readout)
                        m,val,test=design.evaluate(y,splits,permutations)
                        rows.append(dict(**tag,direction="forward",**m))
                        if seed is None:
                            id_="_".join([arch,roi,s,readout,STAGES[i]])
                            by_voxel[id_+"_val"]=val
                            by_voxel[id_+"_test"]=test
                        if readout=="native":
                            m,_,_=rev_designs[key].evaluate(x,splits,permutations)
                            rows.append(dict(**tag,direction="reverse",**m))
            save_table(out/"scores.csv",rows)
            print("PROGRESS",arch,seed,len(rows),"/ 2160",flush=True)
        np.savez_compressed(out/"voxel_scores.npz",**by_voxel)
    assert len(rows)==2160
    info=dict(rows=len(rows),models=list(TAPS),stages=TAPS,seeds=SEEDS,alphas=ALPHAS,
              voxels={r:{s:targets[r,s].shape[1] for s in SUBJECTS} for r in ROIS},splits=[len(i) for i in splits],
              seconds=round(time.monotonic()-tic,2),torch=str(torch.__version__),torchvision=str(torchvision.__version__))
    (out/"COMPLETE.json").write_text(json.dumps(info,indent=2))
    print("COMPLETE",len(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--device",default="cuda")
    for arg in ("loc","rois","images","access-file","out"):
        p.add_argument("--"+arg,type=Path)
    run(p.parse_args())
