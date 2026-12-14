"""All figures are generated from the saved weights and tabulated data."""
import csv
from math import sqrt
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch

from experiment import OUT, SEEDS, METHODS, DATA, SIZES, load
from evaluate import inputs, sample

FIG = Path(__file__).resolve().parent/"figures"
INK, BLUE, RED, GRAY = "#142733", "#146394", "#BF4919", "#5E7079"
COL = dict(ddim=BLUE, fm=RED)
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "pdf.fonttype": 42, "axes.linewidth": .55, "axes.edgecolor": "#B6C4C9",
                     "text.color": INK, "xtick.color": GRAY, "ytick.color": GRAY,
                     "axes.labelcolor": INK, "axes.titlesize": 8.6,
                     "axes.titleweight": "bold", "axes.titlepad": 4,
                     "xtick.major.size": 2., "ytick.major.size": 2.})


def export(fig, name):
    fig.savefig(FIG / f"{name}.pdf", dpi=360, metadata={"CreationDate": None})
    fig.savefig(FIG / f"{name}.png", dpi=205)
    plt.close(fig)


def read(name):
    with (OUT/f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def frame(ax, data, r=2.32):
    ax.set(xticks=[], yticks=[], aspect="equal", xlim=(-r,r), ylim=(-r,r))
    if data == "checker":
        h = sqrt(3)/2
        for i in range(4):
            for j in range(i%2, 4, 2):
                ax.add_patch(Rectangle(((i-2)*h, (j-2)*h), h, h, facecolor="#E0E8EC",
                                       lw=.35, edgecolor="#CAD7DC", zorder=-3))


def dots(ax, x, color, size=.80, alpha=.68):
    ax.scatter(*x.T, s=size, alpha=alpha, lw=0, color=color, rasterized=True)


def paths():
    fig, axs = plt.subplots(2, 5, figsize=(6.84, 2.9))
    fig.subplots_adjust(.006,.024,.994,.913,wspace=.07,hspace=.10)
    titles = ["Target", "DDIM path", "DDIM sample", "FM path", "FM sample"]
    for i, data in enumerate(DATA):
        ref, _, z = inputs(data, SEEDS[0])
        for ax in axs[i]:
            frame(ax, data)
        dots(axs[i,0], ref, GRAY)
        # Deterministic selection of starting points, shared by both learned fields.
        select = (z.abs().amax(1)<2.15).nonzero().flatten()[:20]
        for j, m in enumerate(METHODS):
            model = load(data, m, SEEDS[0])
            path = sample(model, m, z, 8, trace=True)
            ax, end = axs[i, 1+2*j:3+2*j]
            if data=="moons":
                dots(ax, ref, "#BCC9CF", size=.6, alpha=.55)
            for tr in path[:,select].transpose(0,1).numpy():
                ax.plot(*tr.T, lw=.8, color=COL[m], alpha=.90)
                ax.scatter(*tr[0], s=9.5, edgecolors=INK, linewidths=.55,
                           facecolors="white", zorder=3)
                ax.scatter(*tr[-1], s=9.5, color=COL[m], lw=.2, edgecolors="white", zorder=4)
            dots(end, path[-1], COL[m])
    for ax, name, c in zip(axs[0], titles, [INK,BLUE,BLUE,RED,RED]):
        ax.set_title(name, color=c, fontsize=8)
    export(fig, "paths")


def fold():
    pooled = [[], [], []]
    for seed in SEEDS:
        x, _, z = inputs("checker", seed)
        samples = [x] + [sample(load("checker", m, seed), m, z, 8) for m in METHODS]
        for bucket, points in zip(pooled, samples):
            u = points.numpy()/(sqrt(3)/2)+2
            ij = np.floor(u)
            mask = ((ij>=0)&(ij<4)).all(1) & (ij.sum(1)%2==0)
            bucket.append((u-ij)[mask])
    cmap = LinearSegmentedColormap.from_list("heat", ["#F4F8F9", "#8ABEC4", "#186180", "#142E54"])
    fig, axs = plt.subplots(1, 3, figsize=(3.33, 1.56))
    fig.subplots_adjust(.014,.205,.986,.847,wspace=.105)
    for ax, bucket, name in zip(axs, pooled, ["Target", "DDIM", "FM"]):
        points = np.concatenate(bucket)
        counts = np.histogram2d(*points.T, bins=16, range=((0,1),(0,1)), density=True)[0]
        im = ax.imshow(counts.T, origin="lower", extent=(0,1,0,1), vmin=0, vmax=3.0,
                       interpolation="nearest", cmap=cmap)
        ax.add_patch(Rectangle((.25,.25),.5,.5, lw=1.0, ec="#F19632", fc="none"))
        ax.set_title(name, fontsize=8, pad=3)
        ax.set(xticks=[], yticks=[])
    cax = fig.add_axes([.10,.131,.8,.049])
    cb = fig.colorbar(im,cax=cax,orientation="horizontal",ticks=[0,1,2,3])
    cb.ax.set_xticklabels(["0", "1", "2", "3+"])
    cb.ax.tick_params(labelsize=6.7, length=1.6, pad=1.5)
    export(fig,"fold")


def curves():
    rows = read("summary")
    ref = read("reference")
    fig, axs = plt.subplots(1,3,figsize=(6.84,2.08))
    fig.subplots_adjust(.06,.205,.985,.78,wspace=.255)
    for i,(ax,d,f) in enumerate(zip(axs, ("moons","checker","checker"), ("mmd2","mmd2","leak"))):
        ax.set_xscale("log", base=2)
        ax.set_xticks(SIZES, list(map(str,SIZES)))
        ax.set_xlim(.82,77)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=.55, c="#DBE4E9")
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=7.5)
        ax.set_xlabel("NFE", labelpad=1.8, fontsize=7.8)
        if f=="mmd2":
            ax.set_yscale("log")
            ax.set_ylim(.4,900)
            ax.set_yticks([1,10,100], ["1","10","100"])
            ax.minorticks_off()
            v = np.mean([float(r["mmd2"]) for r in ref if r["dataset"]==d])
            ax.axhline(v*1000, color=GRAY, lw=1, ls=(0,(2,2)), label="Real vs. real")
        else:
            ax.set_ylim(10,70)
            ax.set_yticks([10,20,30,40,50,60,70])
        for m in METHODS:
            subset = [r for r in rows if r["grid"]=="uniform" and r["dataset"]==d and r["method"]==m]
            y, err = (np.array([float(r[f+"_"+a]) for r in subset]) * (1000 if i<2 else 100)
                      for a in ("mean","sd"))
            ax.errorbar(SIZES, y, yerr=err, fmt="o-" if m=="ddim" else "s--",
                        ms=3.4, capsize=1.8, elinewidth=.8, markeredgewidth=.75, lw=1.22,
                        color=COL[m],mfc=COL[m] if m=="ddim" else "white",label=m.upper())
        ax.set_title([r"Moons  ·  $10^3$ MMD$^2$",r"Checker  ·  $10^3$ MMD$^2$",
                      "Checker  ·  Invalid (%)"][i],fontsize=8.15)
    h,l = axs[0].get_legend_handles_labels()
    fig.legend([h[1],h[2],h[0]],["DDIM","FM","Real vs. real"], loc="upper center", ncol=3,
               fontsize=7.6,frameon=False,bbox_to_anchor=(.5,1.021),handlelength=2.3)
    export(fig, "curves")


def corrected():
    fig, axs = plt.subplots(2, 4, figsize=(6.84, 3.32))
    fig.subplots_adjust(.006,.017,.994,.922,wspace=.04,hspace=.07)
    for i, d in enumerate(DATA):
        ref, _, z = inputs(d, SEEDS[0], offset=3000)
        model = load(d, "fm", SEEDS[0])
        for j, name in enumerate(("real","none","end","step")):
            ax = axs[i,j]
            frame(ax, d, 2.42)
            pts = ref if j==0 else sample(model, "fm", z, 4, correction=name)
            dots(ax, pts, [GRAY, RED, "#886A9E","#087972"][j], size=1.15, alpha=.63)
            if i==0:
                ax.set_title(["Target", "FM, 4 NFE", "End rescaling", "Step rescaling"][j])
    export(fig,"correction")


if __name__ == "__main__":
    torch.set_num_threads(1)
    FIG.mkdir(exist_ok=True)
    fold()
    paths()
    curves()
    corrected()
