"""Draw the four additional manuscript figures from the archived course results."""
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROIS = ("V1", "hV4", "LOC")
SUBJECTS = ("01", "02", "03")
COLORS = ("#19665d", "#b36035", "#4f5692")
INK = "#23373b"


def read_csv(archive, member):
    return list(csv.DictReader(io.StringIO(archive.read(member).decode("utf-8-sig"))))


def finish(fig, out, filename):
    fig.savefig(out / filename, dpi=360, facecolor="white")
    plt.close(fig)


def style(ax):
    ax.spines[["right", "top"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#82918e")
    ax.grid(axis="y", color="#dce3e1", lw=.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=.6, color="#82918e")


def workflow(out):
    fig, ax = plt.subplots(figsize=(7.2, 3.75))
    fig.subplots_adjust(left=.012, right=.988, top=.99, bottom=.018)
    ax.set(xlim=(0,1), ylim=(0,1))
    ax.axis("off")

    def box(x, y, w, h, title, detail, fill="#f0f5f3"):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.004,rounding_size=0.014",
                                    linewidth=.85, edgecolor="#8da8a0", facecolor=fill))
        ax.text(x+w/2, y+h*.67, title, ha="center", va="center", fontsize=11, color=INK)
        ax.text(x+w/2, y+h*.27, detail, ha="center", va="center", fontsize=9, color="#344a4c")

    def arrow(points):
        xx, yy = zip(*points)
        ax.plot(xx[:-1], yy[:-1], color="#526966", lw=1.0)
        ax.annotate("", xy=points[-1], xytext=points[-2],
                    arrowprops=dict(arrowstyle="-|>",lw=1.0,color="#526966",shrinkA=0,shrinkB=1))

    ax.text(.004,.955,"A   同一批图片的网络特征与脑响应",fontsize=11.6,color=INK)
    box(.005,.593,.227,.195,"THINGS 物体图片","按刺激编号配对")
    box(.300,.733,.300,.145,"视觉网络特征","8 个网络 × 3 个候选阶段")
    box(.300,.497,.300,.145,"三名被试的脑响应","V1、hV4、双侧 LOC")
    box(.685,.590,.307,.205,"独立拟合两种映射","特征 → 脑响应　脑响应 → 特征","#e1efea")
    for y in (.805,.569):
        arrow([(.236,.690),(.266,.690),(.266,y),(.295,y)])
        arrow([(.605,y),(.644,y),(.644,.690),(.680,.690)])
    ax.axhline(.432, color="#c4d1cd", lw=.8, xmin=.005, xmax=.995)
    ax.text(.004,.365,"B   两人训练适配器，第三人评估",fontsize=11.6,color=INK)
    box(.005,.114,.271,.158,"两名被试的 hV4","训练适配器后固定特征")
    box(.323,.198,.334,.125,"用第三人的训练图","拟合正、反向岭回归")
    box(.323,.019,.334,.125,"取第三人的测试图","计算脑与模型的图像间距离")
    box(.710,.198,.282,.125,"双向预测","100 张测试图上的 r","#e1efea")
    box(.710,.019,.282,.125,"表征相似性","两组距离排序的 ρ","#e1efea")
    for y in (.261,.081):
        arrow([(.281,.192),(.300,.192),(.300,y),(.318,y)])
        arrow([(.663,y),(.705,y)])
    finish(fig, out, "图1_实验流程.png")


def layer_profiles(archive, out):
    stages = ("early","middle","late")
    rows = [r for r in read_csv(archive,"all_layer_scores.csv")
            if (r["readout"],r["seed"],r["direction"]) == ("native","ImageNet","forward")]
    values = {(r["arch"],r["roi"],r["stage"],r["subject"]):float(r["r"]) for r in rows}
    models = sorted({r["arch"] for r in rows})
    assert len(models)==8 and len(rows)==len(values)==216
    fig, axes = plt.subplots(1,3,figsize=(7.2,2.05),sharey=True)
    for ax, roi in zip(axes, ROIS):
        model_means = np.array([[np.mean([values[m,roi,stage,s] for s in SUBJECTS])
                                  for stage in stages] for m in models])
        ax.plot(range(3), model_means.T, color="#aebfba", lw=.85, marker="o", ms=2.3)
        ax.plot(range(3), model_means.mean(0), color=COLORS[0], lw=2, marker="o", ms=4)
        style(ax)
        overall = model_means.mean(0)
        peak = overall.argmax()
        ax.set_title(f"{roi}  ·  {('浅层','中层','深层')[peak]} {overall[peak]:.3f}", color=INK, fontsize=10.4)
        ax.set_xticks(range(3), ["浅层","中层","深层"])
        ax.set_xlim(-.12,2.12)
    axes[0].set_ylabel("正向预测  r")
    axes[0].set_ylim(.078,.202)
    axes[0].set_yticks([.08,.12,.16,.20])
    fig.legend([Line2D([],[],color="#aebfba",lw=1),Line2D([],[],color=COLORS[0],marker="o",ms=4,lw=2)],
               ["单个网络（三名被试均值）","八个网络等权平均"],ncol=2,loc="lower center",frameon=False)
    fig.subplots_adjust(left=.086,right=.985,bottom=.31,top=.83,wspace=.18)
    finish(fig,out,"图3_网络层级曲线.png")


def reliability(archive, out, histogram_csv):
    summary = {(r["roi"],r["subject"]):r for r in read_csv(archive,"reliability.csv")}
    bins = np.arange(-7,18)/20
    counts = {}
    if histogram_csv:
        with histogram_csv.open(encoding="utf-8-sig",newline="") as f:
            records = list(csv.DictReader(f))
        for roi in ROIS:
            for s in SUBJECTS:
                rows = sorted((r for r in records if (r["roi"],r["subject"])==(roi,s)),
                              key=lambda r: float(r["bin_left"]))
                assert np.allclose([float(r["bin_left"]) for r in rows],bins[:-1])
                assert np.allclose([float(r["bin_right"]) for r in rows],bins[1:])
                counts[roi,s] = np.array([int(r["count"]) for r in rows])
    else:
        with np.load(io.BytesIO(archive.read("reliability_voxels.npz"))) as voxels:
            for roi in ROIS:
                for s in SUBJECTS:
                    v = voxels[roi+s]
                    assert np.isclose(np.median(v),float(summary[roi,s]["median_r"]))
                    counts[roi,s] = np.histogram(v,bins)[0]
        with (out/"分半可靠性分箱计数.csv").open("w",encoding="utf-8",newline="") as f:
            w = csv.writer(f,lineterminator="\n")
            w.writerow(("subject","roi","bin_left","bin_right","count"))
            for (roi,s),n in counts.items():
                w.writerows((s,roi,lo,hi,k) for lo,hi,k in zip(bins[:-1],bins[1:],n))
    fig, axes = plt.subplots(1,3,figsize=(7.2,2.25),sharex=True,sharey=True)
    for ax, roi in zip(axes, ROIS):
        ax.axvspan(bins[0],0,color="#eff2f1",lw=0,zorder=0)
        ax.axvline(0, color="#75837f", lw=.9, zorder=1)
        for s, color, dash in zip(SUBJECTS,COLORS,("-","--","-.")):
            n = counts[roi,s]
            assert np.all(n>=0) and n.sum()==int(summary[roi,s]["valid"])
            ax.stairs(100*n/n.sum(),bins,color=color,linestyle=dash,lw=1.35,label="被试 "+s)
        style(ax)
        ax.set_title(roi,color=INK,fontsize=11)
        ax.set_xticks([-.3,0,.3,.6])
        ax.set_xlim(bins[0]-.012,bins[-1]+.012)
    axes[0].set_ylabel("体素占比（%）")
    axes[1].set_xlabel("奇偶会话分半相关  r",labelpad=2)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc="lower center",frameon=False)
    fig.subplots_adjust(left=.085,right=.99,bottom=.35,top=.85,wspace=.15)
    finish(fig,out,"图5_分半可靠性直方图.png")


def transfer(archive, out):
    scores = [r for r in read_csv(archive,"scores.csv") if r["condition"]=="unseen" and r["roi"]=="hV4"]
    val = {(r["held"],int(r["draw"]),int(r["seed"]),r["method"]):float(r["decoding"]) for r in scores}
    assert len(val)==len(scores)==81
    fig, axes = plt.subplots(1,2,figsize=(7.2,2.5),sharex=True,sharey=True)
    for ax, ref, title in zip(axes,("Lu","Ours-shuffled"),("A   双向训练减 Lu 正向监督","B   双向训练减反向同类错配")):
        for j,(s,color) in enumerate(zip(SUBJECTS,COLORS)):
            deltas = np.array([[val[s,d,k,"Ours"]-val[s,d,k,ref] for k in (11,22,33)]
                               for d in (101,202,303)])
            y = 2-j
            for draw,row in enumerate(deltas):
                ax.scatter(row,y+(1-draw)*.19+np.array([-.03,0,.03]),marker=("o","s","^")[draw],
                           s=22,linewidths=.85,facecolor="white",edgecolor=color,zorder=3)
            avg = deltas.mean()
            ax.scatter([avg],[y],marker="D",s=38,edgecolor="white",
                       linewidths=.5,facecolor=color,zorder=4)
            ax.text(.143,y,f"{avg:+.3f}",ha="right",va="center",fontsize=8.5,color=INK)
        style(ax)
        ax.grid(False,axis="y")
        ax.grid(axis="x",color="#dce3e1",lw=.6)
        ax.axvline(0,color="#687a77",lw=.85)
        ax.set_title(title,fontsize=10.5,loc="left",color=INK)
        ax.set(ylim=(-.45,2.55),xlim=(-.006,.145))
        ax.text(.143,2.41,"均值",ha="right",fontsize=8.3,color=INK)
        ax.set_xticks([0,.03,.06,.09,.12])
        ax.set_yticks([2,1,0],["被试 01","被试 02","被试 03"])
        ax.tick_params(axis="y",length=0)
    fig.text(.53,.173,"hV4 反向预测相关差值  Δr",ha="center",fontsize=10)
    fig.legend([Line2D([],[],ls="",marker=m,color="#526966",mfc="white" if m!="D" else "#526966",ms=5)
                for m in ("o","s","^","D")],
               ["类别抽样 1","类别抽样 2","类别抽样 3","九次均值"],loc="lower center",ncol=4,frameon=False)
    fig.subplots_adjust(left=.105,right=.987,bottom=.35,top=.84,wspace=.19)
    finish(fig,out,"图6_未见类别配对差值.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("roi-results","generalization","out","font"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--histogram",type=Path,help="Public binned counts for the summary-only archive")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    font_manager.fontManager.addfont(str(args.font))
    plt.rcParams.update({"font.family":font_manager.FontProperties(fname=str(args.font)).get_name(),
                         "axes.unicode_minus":False,"font.size":10,"text.color":INK})
    workflow(args.out)
    with ZipFile(args.roi_results) as arch:
        layer_profiles(arch,args.out)
    with ZipFile(args.generalization) as arch:
        reliability(arch,args.out,args.histogram)
        transfer(arch,args.out)
