"""Summarize the published run archives and draw the two manuscript figures."""
import argparse
import csv
import io
import zipfile
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from scipy.stats import rankdata, spearmanr

R = ("V1", "hV4", "LOC")
S = ("01","02","03")
MODELS = ("AlexNet","VGG-16","ResNet-18","DenseNet-121","MobileNetV2","ViT-B/32","Swin-T","MaxViT-T")

def rows(archive, member):
    with zipfile.ZipFile(archive) as z:
        return list(csv.DictReader(io.TextIOWrapper(z.open(member),encoding="utf-8-sig")))

def save(path,data):
    with path.open("w",encoding="utf-8-sig",newline="") as h:
        w=csv.DictWriter(h,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

def main(a):
    out=a.out
    out.mkdir(exist_ok=True,parents=True)
    if a.font:
        font_manager.fontManager.addfont(a.font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=a.font).get_name()
    plt.rcParams.update({"axes.unicode_minus":False,"font.size":10})
    g=rows(a.roi_results,"group_means.csv")
    vals={(r["model"],r["roi"],r["direction"]):float(r["mean_test_r"]) for r in g if r["readout"]=="native"}
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.28),sharey=True)
    cmap=LinearSegmentedColormap.from_list("ink",["#f4f7f5","#b5d4c9","#49897c","#214c51"])
    for ax,d,ttl in zip(axs,["forward","reverse"],["A   图像特征 → 脑响应","B   脑响应 → 图像特征"]):
        m=np.array([[vals[k,r,d] for r in R] for k in MODELS])
        # Shared scale across both panels, with exact per-cell values.
        im=ax.imshow(m,cmap=cmap,vmin=0,vmax=.60,aspect="auto")
        ax.set_xticks(range(3),R)
        ax.set_yticks(range(8),MODELS)
        ax.tick_params(length=0)
        ax.xaxis.tick_top()
        ax.set_title(ttl,loc="left",fontsize=11,pad=9)
        for spine in ax.spines.values(): spine.set_visible(False)
        for (i,j),v in np.ndenumerate(m):
            ax.text(j,i,f"{v:.3f}",ha="center",va="center",color="white" if v>.40 else "#122625",fontsize=10)
    fig.subplots_adjust(left=.175,right=.965,bottom=.18,top=.82,wspace=.09)
    scale=fig.colorbar(im,cax=fig.add_axes([.42,.082,.40,.027]),orientation="horizontal",ticks=[0,.2,.4,.6])
    scale.outline.set_visible(False)
    scale.ax.tick_params(labelsize=8.5,length=2,pad=1)
    fig.text(.39,.095,"测试相关  r",ha="right",va="center",fontsize=9)
    fig.savefig(out/"图2_双向预测.png",dpi=360,facecolor="white")
    plt.close(fig)
    data=rows(a.train_results,"scores.csv")
    def agg(method,sub,k,roi="hV4"):
        return mean(float(r[k]) for r in data if r["held"]==sub and r["method"]==method and r["roi"]==roi)
    fig,axs=plt.subplots(1,2,figsize=(7.2,2.55))
    for ax,k,ttl in zip(axs,["decoding","rsa"],["A   反向预测的变化  Δr","B   表征相似性的变化  Δρ"]):
        ax.axhline(0,color="#526363",lw=.9,ls="--")
        for s,c,m in zip(S,["#19665d","#b36035","#4f5692"],["o","s","^"]):
            base=agg("Lu",s,k)
            ax.plot([0,1],[agg(method,s,k)-base for method in ("Ours-shuffled","Ours")],marker=m,color=c,lw=1.3,ms=5.5,label="被试 "+s)
        ax.set_xticks([0,1],["反向同类错配","双向训练"])
        ax.set_title(ttl,fontsize=10.8,loc="left",pad=6)
        ax.tick_params(axis="both",length=0,labelsize=9)
        ax.grid(axis="y",color="#d8dfdc",lw=.6)
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_xlim(-.23,1.23)
    axs[0].set(ylim=(-.004,.076),yticks=[0,.02,.04,.06])
    axs[1].set(ylim=(-.016,.016),yticks=[-.015,-.010,-.005,0,.005,.010,.015])
    fig.legend(*axs[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False,fontsize=9)
    fig.subplots_adjust(left=.095,right=.975,bottom=.30,top=.85,wspace=.38)
    fig.savefig(out/"图4_逐被试比较.png",dpi=360,facecolor="white")
    plt.close(fig)
    summary=[]
    for m in ["Frozen","CE","Li","Lu","Ours","Ours-shuffled"]:
        for roi in R:
            rec=dict(method=m,roi=roi)
            for k in ["encoding","decoding","rsa","effective_rank","test_top1","test_top5"]:
                rec[k]="" if m=="Frozen" and "top" in k else mean(agg(m,s,k,roi) for s in S)
            summary.append(rec)
    save(out/"训练条件均值.csv",summary)
    with zipfile.ZipFile(a.train_results) as z, np.load(io.BytesIO(z.read("baseline_split.npz"))) as sp:
        test,names=sp["test"],sp["stimulus"]
    ref=[]
    with np.load(a.loc) as loc, np.load(a.rois) as extra:
        assert len(test)==100 and np.array_equal(names,loc["image"]) and np.array_equal(names,extra["image"])
        for roi in R:
            geom=[]
            for s in S:
                mat=(loc["s"+s] if roi=="LOC" else extra[roi+s])[test].astype(float)
                pairs=(1-np.corrcoef(mat))[np.triu_indices(len(mat),1)]
                assert len(pairs)==4950 and np.isfinite(pairs).all()
                geom.append(rankdata(pairs))
            for i,s in enumerate(S):
                others=np.mean(np.delete(geom,i,axis=0),axis=0)
                ref.append(dict(roi=roi,subject=s,spearman_rho=float(spearmanr(geom[i],others)[0])))
    save(out/"脑间表征参照.csv",ref)
    print("Cross-subject RSA",[(roi, round(mean(row["spearman_rho"] for row in ref if row["roi"]==roi),4)) for roi in R])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for nm in ("roi-results","train-results","loc","rois","out"):
        p.add_argument("--"+nm,type=Path,required=True)
    p.add_argument("--font")
    main(p.parse_args())
