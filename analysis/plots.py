"""One function per plot. All inputs are local aggregate measurements."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

INK, GRAY, LINE = "#142F48", "#50677B", "#DDE6EB"
RUST, BLUE, TEAL, GOLD = "#BB4D22", "#425BB2", "#00776B", "#99651B"
COLORS = [RUST, BLUE, TEAL]
MARKS = ["o", "s", "^"]
mpl.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": GRAY, "ytick.color": GRAY, "axes.edgecolor": LINE,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlepad": 10,
    "axes.axisbelow": True, "grid.color": LINE, "legend.frameon": False,
    "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42,
    "svg.hashsalt": "persian", "svg.fonttype": "path"
})


def data(name):
    return pd.read_csv(Path("results") / (name + ".csv"))


def panels(height=3.0, left=.08, bottom=.22, top=.84, gap=.26):
    fig, axes = plt.subplots(1, 2, figsize=(9, height))
    fig.subplots_adjust(left=left, right=.97, top=top, bottom=bottom, wspace=gap)
    return fig, axes


def interval(ax, y, x, low, high, color, marker="o"):
    ax.errorbar(x, y, xerr=[[x-low], [high-x]], color=color, fmt=marker,
                markersize=7, capsize=4, lw=2, markeredgewidth=1.3)


def replay_test():
    d = data("report/test").query("second == 'base'")
    fig, axes = panels(2.7, left=.126, bottom=.24, top=.82, gap=.4)
    for ax, lang, label in zip(axes, ["fa","en"], ["Persian", "English"]):
        ax.set_title(label + "  /  test perplexity", loc="left")
        ax.grid(axis="x")
        ax.set_yticks([2,1,0], ["0% replay", "10% replay", "20% replay"])
        ax.set(xlim=(-43,-29) if lang=="fa" else (-12,7), ylim=(-.45,2.45),
               xlabel="Change from base (%)")
        if lang == "en":
            ax.axvline(0, color=GRAY, ls="--", lw=1)
        for i, row in enumerate(d[d.language==lang].itertuples()):
            interval(ax, 2-i, row.ppl_change_pct, row.ppl_low95, row.ppl_high95, COLORS[i], MARKS[i])
            ax.annotate(f"{row.ppl_change_pct:+.2f}%", (row.ppl_high95,2-i),
                        xytext=(6,0), textcoords="offset points", va="center",
                        color=COLORS[i], weight="bold", fontsize=9)
    return fig


def curves():
    d = data("report/curves")
    fig, axes = panels(3.35, top=.76, bottom=.19)
    for ax, lang, title in zip(axes, ["fa","en"], ["Persian", "English"]):
        ax.grid(axis="y")
        ax.set_title(title + "  /  validation NLL", loc="left")
        for i, rate in enumerate([0,10,20]):
            rows = d[(d.language==lang) & (d.model=="replay"+str(rate))].sort_values("step")
            ax.plot(rows.step, rows.nll, c=COLORS[i], marker=MARKS[i], ms=5,
                    lw=2, ls=["-","--","-"][i], label=f"{rate}% English")
        ax.axhline(rows.nll.iloc[0], c=GRAY, ls=":", label="Base")
        ax.set(xticks=[0,100,200,300,400,490], xlabel="Optimizer update")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4)
    return fig


def regularization():
    d = data("report/validation").set_index("model")
    fig, axes = panels(3.2, left=.18, gap=.1, bottom=.20)
    order = ["replay0","uniform","uniform003","l2_01","l2_1","replay10","replay20"]
    labels = ["Persian only","EWC 0.001","EWC 0.003","L2 0.01","L2 0.1","Replay 10%","Replay 20%"]
    for i, ax in enumerate(axes):
        ax.grid(axis="x")
        ax.set_title(["Persian gain retained", "English NLL change"][i], loc="left")
        ax.set_yticks(range(7), labels if not i else [""]*7)
        ax.set(ylim=(6.55,-.55), xlim=[(78,106),(-.07,.041)][i],
               xlabel=["% of Persian-only gain","Nats per target vs base"][i])
        ax.axvline([100,0][i], c=GRAY, ls="--", lw=1)
        for j, k in enumerate(order):
            co = [RUST,BLUE,BLUE,GOLD,GOLD,TEAL,TEAL][j]
            value = [d.loc[k,"gain_pct"], d.loc[k,"en"]-d.loc["base","en"]][i]
            ax.scatter(value,j,c=co,s=45)
            ax.annotate(f"{value:.2f}" if not i else f"{value:+.4f}",(value,j),
                        xytext=(7,0),textcoords="offset points",va="center",color=co,fontsize=9,bbox=dict(facecolor="white",edgecolor="none",pad=0.1))
    return fig


def gradients():
    d = data("day6/tables/layers")
    cmap = LinearSegmentedColormap.from_list("cosine", [RUST,"#FBFAF7",TEAL])
    fig, axes = plt.subplots(3, 1, figsize=(9,4.35), sharex=True)
    fig.subplots_adjust(left=.16,right=.89,top=.90,bottom=.15,hspace=.22)
    for ax, rate in zip(axes, [0,10,20]):
        z = d[d.replay==rate].pivot(index="step",columns="layer",values="cosine")
        im = ax.imshow(z, aspect="auto", cmap=cmap, vmin=-.15, vmax=.15)
        ax.set_yticks(range(5), z.index, fontsize=8)
        ax.set_ylabel(f"{rate}% replay", weight="bold", labelpad=12)
        ax.set_xticks(range(24),range(24),fontsize=9)
    axes[0].set_title("Persian–English gradient cosine by update", loc="left")
    axes[-1].set_xlabel("Transformer block")
    fig.colorbar(im, cax=fig.add_axes([.91,.15,.014,.75]),ticks=[-.15,-.075,0,.075,.15])
    return fig


def restore():
    d = data("day9/restoration")
    fig, axes = panels(2.55, left=.13, gap=.16, bottom=.245, top=.805)
    for ax, lang, title in zip(axes, ["en","fa"],["English","Persian"]):
        sub = d[d.language==lang].set_index("case")
        ax.set_title(title + "  /  validation NLL change", loc="left")
        ax.grid(axis="x")
        ax.axvline(0,c=GRAY,lw=1)
        ax.set_yticks(range(5),["Layer 2","Layer 21","Both","Layer 3","Layer 23"] if lang=="en" else [""]*5)
        ax.set(xlim=(-.007,.019), ylim=(4.55,-.55), xlabel="Nats per target vs Persian only")
        for i,k in enumerate(["layer2","layer21","both","layer3","layer23"]):
            x = sub.loc[k,"delta_vs_none"]
            co = TEAL if x<0 else RUST
            ax.barh(i,x,color=co,height=.46)
            ax.text(max(x,0)+.0004,i,f"{x:+.4f}",va="center",fontsize=9,color=co)
    return fig


def projection():
    d = data("day9/prediction_blocks").query("model == 'replay0'")
    fig, axes = panels(3.05,left=.10,gap=.34)
    for ax, key, label in zip(axes, ["near","full"], ["10% of displacement","Full displacement"]):
        x, y = d["pred_"+key], d["actual_"+key]
        ax.grid()
        ax.scatter(x,y,c=np.where(y>0,RUST,TEAL),alpha=.8,s=20)
        ax.axhline(0,c=GRAY,ls="--",lw=1)
        ax.plot([x.min(),0],[x.min(),0],c=GRAY,lw=1)
        ax.set_title(f"{label}    r = {x.corr(y):.3f}", loc="left")
        ax.set(xlabel="Predicted ΔNLL",ylabel="Observed ΔNLL")
    return fig


def weighting():
    d = data("day10/paired").query("first=='risk' and second in ['uniform','random']")
    fig, ax = plt.subplots(figsize=(9,2.55))
    fig.subplots_adjust(left=.265,right=.96,bottom=.24,top=.81)
    ax.axvline(0, color=GRAY, lw=1)
    ax.grid(axis="x")
    labels=[]
    for i,(l,k,title) in enumerate([("en","nll","English"),("en","worst8","Worst eight"),("fa","nll","Persian")]):
        for j, name in enumerate(["uniform","random"]):
            row=d[(d.language==l)&(d.metric==k)&(d.second==name)].iloc[0]
            interval(ax, i*2+j, row.delta*1000,row.low95*1000,row.high95*1000,[BLUE,TEAL][j],MARKS[j])
            labels.append(f"{title}  vs  {name}")
    ax.set_yticks(range(6),labels,fontsize=9)
    ax.set(ylim=(5.6,-.6),xlim=(-1.5,3),xlabel="VW-EWC minus comparator  (thousandths of a nat per target)")
    ax.set_title("Validation differences at λ = 0.001     /     Negative favors VW-EWC",loc="left")
    return fig


def boundaries():
    d = data("report/english")
    y = d.risk - d.base
    fig, axes = panels(3.1, left=.095, gap=.35)
    for ax, target, title in zip(axes,[y,y-d.early],["Final change from base","Further change after update 50"]):
        ax.grid()
        ax.axhline(0,c=GRAY,lw=1)
        for n in range(3):
            idx = d.eos==n
            ax.scatter(d.early[idx],target[idx],c=COLORS[n],marker=MARKS[n],
                       s=29, label=f"{n} EOS",alpha=.85)
        ax.set_title(title,loc="left")
        ax.set(xticks=[-.12,-.08,-.04,0,.04], xlabel="Update 50 minus base",ylabel="English ΔNLL")
    axes[0].legend(loc="upper left", fontsize=8)
    return fig


def training():
    updates = json.loads(Path("results/day6/history.json").read_text())["runs"]["0"]["updates"]
    d = pd.DataFrame(updates)
    fig, axes = panels(3.15,left=.08)
    for ax in axes:
        ax.grid(axis="y")
        ax.set(xlabel="Optimizer update",xticks=[0,100,200,300,400,490])
    axes[0].plot(d.step,d.loss,c="#9AB1C2",lw=.8)
    axes[0].plot(d.step,d.loss.rolling(25).mean(),c=INK,lw=2,label="25-update mean")
    axes[0].legend(fontsize=9)
    axes[0].set_title("Persian-only training NLL",loc="left")
    axes[1].scatter(d.step,d.grad_norm,s=6,color=TEAL,alpha=.55)
    axes[1].set_yscale("log")
    peak=d.loc[d.grad_norm.idxmax()]
    axes[1].annotate(f"Step {int(peak.step)}  /  {peak.grad_norm:.2f}",(peak.step,peak.grad_norm),
                     xytext=(8,-4),textcoords="offset points",color=RUST)
    axes[1].set_title("Gradient norm before clipping",loc="left")
    return fig


PLOTS = {fn.__name__:fn for fn in (replay_test,curves,regularization,gradients,restore,
                                    projection,weighting,boundaries,training)}
if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--only", choices=PLOTS, nargs="+")
    parser.add_argument("--formats", choices=["pdf","png","svg"],nargs="+",default=["pdf","png","svg"])
    args=parser.parse_args()
    Path("figures").mkdir(exist_ok=True)
    for name in args.only or PLOTS:
        fig=PLOTS[name]()
        for fmt in args.formats:
            fig.savefig(f"figures/{name}.{fmt}",dpi=300)
        plt.close(fig)
        print(name)
