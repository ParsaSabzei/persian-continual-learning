"""One CPU command rebuilds the Day 6 tables, individual figures and figure book."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from . import gradient_analysis, drift_analysis, check_results
from .gradient_analysis import ROOT

FIG = ROOT / "figures"
NAVY, GREY, TEAL = "#162e40", "#536b7d", "#007769"
COLOR = {0:"#b45122", 10:"#485fb4", 20:TEAL}
MARK = {0:"o", 10:"s", 20:"^"}
plt.rcParams.update({"font.size":11, "text.color":NAVY, "axes.labelcolor":NAVY,
                     "xtick.color":GREY, "ytick.color":GREY, "axes.edgecolor":"#b9c9d1",
                     "axes.spines.top":False, "axes.spines.right":False,
                     "axes.axisbelow":True, "axes.labelpad":8, "pdf.fonttype":42})


def page(num, kind, title, caption, note):
    f = plt.figure(figsize=(12,7.2))
    f.text(.055,.927, f"{num:02d}    /    {kind.upper()}", color=TEAL, weight="bold", size=11)
    f.text(.945,.927, "Qwen2.5-0.5B     /     Wikipedia     /     Seed 42", ha="right",color=GREY)
    f.text(.055,.841,title, size=21, weight="bold")
    f.text(.055,.093, caption, weight="bold", size=11.4)
    f.text(.055,.046, note, color=GREY, size=10.4)
    return f


def save(f, name, book):
    f.savefig(FIG/(name+".png"),dpi=180)
    f.savefig(FIG/(name+".pdf"))
    book.savefig(f)
    plt.close(f)


def line(ax, d, metric, r):
    ax.plot(d.step,d[metric], color=COLOR[r], marker=MARK[r], lw=2.3, ms=7,
            label=f"{r}% English", ls="--" if r==10 else "-")


def validation(v, lang, book):
    fa = lang == "fa"
    if fa:
        f = page(1,"Validation   /   Persian","Persian loss falls at every measured checkpoint",
                 "Persian-only training ends at 1.7254 nats per target. The two replay runs finish at 1.7534 and 1.7591.",
                 "Each run uses 2,007,040 input tokens. Validation uses the same 64 Persian blocks at each checkpoint.")
    else:
        f = page(2,"Validation   /   English","English loss falls early, then rises in all three runs",
                 "At 0% replay, update 350 is the first measurement above the starting loss. Both replay runs finish below it.",
                 "Rings mark the best observed English validation scores. Test scores use the base and the three final checkpoints.")
    ax = f.add_axes([.113,.245,.818,.5])
    ax.grid(axis="y",color="#e2e8eb")
    ax.axhline(v[lang].iloc[0],color=GREY,ls="--",lw=1.3)
    for r,d in v.groupby("replay"):
        line(ax,d,lang,r)
        if not fa:
            best = d.loc[d.en.idxmin()]
            ax.scatter(best.step,best.en,s=195,facecolor="none",edgecolor=COLOR[r],lw=1.3)
            ax.annotate(f"{int(best.step)}",(best.step,best.en),xytext=(0,15 if r==10 else -23),textcoords="offset points",
                        ha="center",color=COLOR[r],weight="bold")
    ax.set(xticks=v.step.unique(),xlabel="Optimizer update",ylabel="Mean NLL (nats per target)",
           ylim=(1.68,2.27) if fa else (2.751,2.869))
    ax.text(485,v[lang].iloc[0]+(.007 if fa else .002), "Base model",ha="right",color=GREY)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.14),ncol=3,frameon=False)
    save(f, "01_persian" if fa else "02_english",book)


def forest(p,book):
    f = page(3,"Test   /   Paired article bootstrap","Every paired interval excludes zero on this test set",
             "Negative differences favor the first model. At 10% replay, English improves over base and Persian trails 0% replay.",
             "10,000 paired resamples per language. The 95% intervals are pointwise and reflect article sampling for these fixed weights.")
    labels = ["0% − base","10% − base","20% − base","10% − 0%","20% − 0%","20% − 10%"]
    for i, lang in enumerate(["fa","en"]):
        ax = f.add_axes([.164+i*.447,.253,.335,.47])
        ax.set_title(["Persian   /   107 articles","English   /   110 articles"][i],weight="bold",pad=16)
        ax.axvline(0,color=GREY,lw=1,ls="--")
        ax.axhline(2.5,color="#cdd9de")
        ax.grid(axis="x",color="#e7edf0")
        rows = p[p.language==lang].iloc[[0,1,3,2,4,5]]
        for y, row in enumerate(rows.itertuples()):
            r = int(row.first[6:])
            ax.plot([row.low95,row.high95],[y,y],color=COLOR[r],lw=2.6,solid_capstyle="round")
            ax.plot(row.delta_nll,y,marker=MARK[r],ms=7,color=COLOR[r])
            ax.annotate(f"{row.delta_nll:+.4f}",(row.high95,y),xytext=(8,0),
                        textcoords="offset points",va="center",fontsize=10,weight="bold",bbox=dict(fc="white",ec="none",pad=.5))
        ax.set(yticks=range(6),yticklabels=labels if not i else [],ylim=(5.55,-.55),
               xlim=(-.565,.23) if not i else (-.128,.074),xlabel="NLL difference (nats per target)")
        ax.tick_params(axis="y",length=0,pad=10)
        ax.spines["left"].set_visible(False)
    save(f,"03_paired",book)


def tradeoff(p,t,book):
    f = page(4,"Test   /   Adaptation and retention","10% replay gives the largest Persian gain with no English loss",
             "The 10% run keeps 95.28% of the Persian-only NLL gain. The 20% run keeps 92.55% and scores best in English.",
             "Each arm shows a marginal 95% interval versus base. The weighted comparison uses point estimates for these three runs.")
    ax = f.add_axes([.116,.255,.47,.475])
    ax.set(xlabel="Persian gain (nats per target)",ylabel="English gain (nats per target)",
           xlim=(-.04,.59),ylim=(-.045,.12))
    ax.grid(color="#e2e8eb")
    ax.axhline(0,color=GREY,lw=1,ls="--")
    ax.plot(0,0,"D",color=NAVY)
    ax.annotate("Base",(0,0),xytext=(9,7),textcoords="offset points")
    for r in COLOR:
        rows = p[(p.second=="base") & (p["first"]==f"replay{r}")].set_index("language").loc[["fa","en"]]
        x,y = -rows.delta_nll
        ax.hlines(y,-rows.high95.fa,-rows.low95.fa,color=COLOR[r],lw=2)
        ax.vlines(x,-rows.high95.en,-rows.low95.en,color=COLOR[r],lw=2)
        ax.plot(x,y,MARK[r],ms=9,color=COLOR[r])
        ax.annotate(f"{r}%",(-rows.high95.fa,y),xytext=(-9,0),textcoords="offset points",
                    color=COLOR[r],ha="right",va="center",weight="bold")
    f.text(.64,.703,"How much does English count?",weight="bold",size=13)
    f.text(.64,.636,"Maximize the weighted gain",color=GREY)
    f.text(.64,.582,"(1 − λ) × Persian  +  λ × English",size=12)
    for i,(r,label) in enumerate(zip(COLOR,[f"λ below {t[0]:.3f}",f"λ from {t[0]:.3f} to {t[1]:.3f}",f"λ above {t[1]:.3f}"])):
        f.text(.64,.495-.072*i,label)
        f.text(.919,.495-.072*i,f"{r}%",ha="right",color=COLOR[r],weight="bold",size=13)
    f.text(.64,.255,"Adjacent runs tie at the exact cutoffs.\nHigher gains are better on both axes.",color=GREY,linespacing=1.5,size=10)
    save(f,"04_tradeoff",book)


def heatmaps(layers, metric, book):
    drift = metric=="drift"
    if drift:
        f = page(6,"Diagnostics   /   Relative parameter drift","The same layers tend to move most across runs",
                 "Layer 16 has the largest final drift at 0% and 10% replay. Layer 3 leads at 20%, just ahead of layer 16.",
                 "Drift is the L2 size of a layer’s change divided by its initial L2 norm. Final layer rankings have Spearman correlations of 0.92–0.98.")
    else:
        f = page(5,"Diagnostics   /   Layer gradients","Layer 21 shows conflict at every measured checkpoint",
                 "Only layer 21 has a negative Persian–English cosine in all 15 cells across the three runs. Step zero is shared.",
                 "Each column uses eight fixed diagnostic blocks per language. Red indicates opposing gradients and blue indicates agreement.")
    for i,(r,d) in enumerate(layers.groupby("replay")):
        ax = f.add_axes([.104+i*.261,.236,.228,.515])
        mat = d.pivot(index="layer",columns="step",values=metric)
        if drift:
            im = ax.imshow(100*mat,aspect="auto",cmap="YlGnBu",vmin=0,vmax=.85,interpolation="nearest")
        else:
            im = ax.imshow(mat,aspect="auto",cmap="RdBu",vmin=-.15,vmax=.15,interpolation="nearest")
        ax.set_title(f"{r}% English",color=COLOR[r],weight="bold",pad=10)
        ax.set(xticks=range(5),xticklabels=mat.columns,yticks=range(24),xlabel="Update")
        ax.tick_params(length=0,labelsize=9.3,pad=5)
        if i==0:
            ax.set_ylabel("Transformer layer")
        else:
            ax.set_yticklabels([])
        if not drift:
            ax.add_patch(plt.Rectangle((-.49,20.5),4.98,1,fill=False,edgecolor=NAVY,lw=1.1))
    cb=f.colorbar(im,cax=f.add_axes([.885,.236,.015,.515]))
    cb.set_label("Relative drift (%)" if drift else "Gradient cosine")
    save(f,"06_drift" if drift else "05_cosine",book)


def comparison(g, book):
    f = page(7,"Diagnostics   /   Gradient direction","Replay can improve English even when gradients disagree",
             "At 20% replay, the final raw cosine is −0.018. Mixing the same two diagnostic gradients raises English alignment to +0.262.",
             "The right panel uses the nominal replay fraction at each snapshot. Actual updates also depend on batch composition and optimizer state.")
    for i,metric in enumerate(["cosine","mixed"]):
        ax = f.add_axes([.094+.466*i,.25,.382,.445])
        ax.set_title(["Persian vs. English","Hypothetical mixture vs. English"][i],weight="bold",pad=12)
        ax.axhline(0,color=GREY,ls="--",lw=1)
        ax.grid(axis="y",color="#e2e8eb")
        for r,d in g.groupby("replay"):
            line(ax,d,metric,r)
        ax.set(xticks=g.step.unique(),xlabel="Diagnostic update",ylabel="Cosine similarity",
               ylim=(-.055,.046) if not i else (-.055,.29))
        if not i:
            f.legend(*ax.get_legend_handles_labels(),loc="center",bbox_to_anchor=(.5,.786),ncol=3,frameon=False)
    save(f,"07_mixture",book)


def overlap(df,book):
    f = page(8,"Test   /   Sensitivity to repeated passages","Persian improves even after excluding matching blocks",
             "At 10% replay, the 42 flagged Persian blocks account for 55.2% of the total gain. All three runs still improve on the other 86.",
             "A flag means a 32-token chunk occurs in the training pool. Filtering changes the sample. The single flagged English block is omitted here.")
    for i,lang in enumerate(["fa","en"]):
        ax = f.add_axes([.095+.465*i,.26,.38,.45])
        ax.set_title(["Persian","English"][i],weight="bold",pad=10)
        ax.grid(axis="y",color="#e2e8eb")
        ax.axhline(0,color=GREY,lw=1)
        data = df[df.language==lang]
        if i:
            data = data[data.subset!="flagged"]
        for j,r in enumerate(COLOR):
            s = data[data.model==f"replay{r}"]
            bars = ax.bar(np.arange(len(s))+(j-1)*.25,s.gain,.23,color=COLOR[r],label=f"{r}% English")
            ax.bar_label(bars,fmt="%.3f",size=8.5,padding=3)
        labels = ["All\n128 blocks","Unflagged\n86 blocks","Flagged\n42 blocks"] if not i else ["All\n128 blocks","Unflagged\n127 blocks"]
        ax.set(xticks=range(len(s)),xticklabels=labels,ylim=(-.001,.88) if not i else (-.03,.099),
               ylabel="Base − trained NLL (nats per target)")
        if not i:
            f.legend(*ax.get_legend_handles_labels(),loc="center",bbox_to_anchor=(.5,.785),ncol=3,frameon=False)
    save(f,"08_overlap",book)


def spike(block,book):
    probe = json.loads((ROOT/"probe187.json").read_text())
    f = page(9,"Training   /   Block 187","One Persian block appears in all three peak batches",
             "In a separate check at the initial weights, only the first input token changes. All 511 prediction targets stay fixed.",
             "The recorded spikes occurred after training began. The fixed-weight comparison cannot determine their cause at those updates.")
    ax = f.add_axes([.103,.295,.355,.41])
    ax.set_title("Recorded pre-clipping peaks",weight="bold",pad=16)
    ax.grid(axis="y",color="#e2e8eb")
    peaks = block["peaks"]
    labels = [f"{p['replay']}% replay\nStep {p['step']}" for p in peaks]
    bars = ax.bar(labels,[p["norm"] for p in peaks],color=[COLOR[p["replay"]] for p in peaks],width=.57)
    ax.bar_label(bars,fmt="%.2f",padding=5,weight="bold")
    ax.set(ylim=(0,124),ylabel="Batch gradient L2 norm")
    f.text(.547,.735,"Initial weights   /   Single block",weight="bold",size=13)
    for i, (name, data) in enumerate([("First token",None),("End of text",probe["blocks"]["fa187"]),
                                       ("Newline",probe["newline_first"])]):
        y = .655-i*.068
        f.text(.547,y,name,weight="bold" if not i else "normal")
        f.text(.802,y,f"{data['loss']:.4f}" if data else "Mean NLL",ha="right",weight="bold" if not i else "normal")
        f.text(.94,y,f"{data['norm']:.2f}" if data else "Grad. norm",ha="right",weight="bold" if not i else "normal")
    f.text(.547,.413,"Initial weights   /   Mean gradient norm",weight="bold",size=13)
    for i, (name, data) in enumerate([("Batch",None)]+list(probe["batches"].items())):
        y = .357-i*.053
        f.text(.547,y,name+"% replay" if data else name,weight="bold" if not i else "normal")
        f.text(.802,y,f"{data['with187']:.2f}" if data else "All 8",ha="right",weight="bold" if not i else "normal")
        f.text(.94,y,f"{data['without187']:.2f}" if data else "Omit 187",ha="right",weight="bold" if not i else "normal")
    save(f,"09_block187",book)


def main():
    FIG.mkdir(parents=True,exist_ok=True)
    validation_data, global_data, layers, block = gradient_analysis.main()
    drift_analysis.main(layers)
    paired, sensitivity, thresholds = check_results.main()
    with PdfPages(FIG/"Day6-figures.pdf") as book:
        for lang in ["fa","en"]:
            validation(validation_data,lang,book)
        forest(paired,book)
        tradeoff(paired,thresholds,book)
        for metric in ["cosine","drift"]:
            heatmaps(layers,metric,book)
        comparison(global_data,book)
        overlap(sensitivity,book)
        spike(block,book)
    print("Saved figures to", FIG)


if __name__ == "__main__":
    main()
