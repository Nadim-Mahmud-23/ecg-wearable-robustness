"""
Figures (v2) for the Journal of Electrocardiology manuscript.  300 dpi PNG + PDF.

Fig 1  study design schematic
Fig 2  single-lead input: 12-lead probe applied to lead I/II (naive) vs lead-matched probe
Fig 3  AUROC vs SNR for each noise type (PTB-XL; Chapman in supplement)
Fig 4  per-class AUROC, 12-lead vs matched lead I
Fig 5  reliability diagrams (clean 12-lead, matched lead I, 12-lead + em 6 dB)
Fig 6  real-device AF detection (CinC 2017 / AliveCor)
Fig S* rank agreement, Chapman SNR curves, HuBERT missing-lead ablation

Usage:  python -m src.figures
"""
from __future__ import annotations

import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from . import config as C
from . import metrics as M

T, F = C.TABLES_DIR, C.FIGURES_DIR
F.mkdir(parents=True, exist_ok=True)

# fixed family -> colour (validated categorical palette; never re-assigned by rank)
FAM = ["handcrafted", "random_conv", "xresnet1d50", "hubert_small", "ecgfounder", "st_mem"]
COL = dict(zip(FAM, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]))
MRK = dict(zip(FAM, ["o", "s", "^", "D", "v", "P"]))
LS = dict(zip(FAM, ["-", "--", "-.", "-", "--", "-."]))
LAB = {"handcrafted": "Handcrafted", "random_conv": "Random conv.",
       "xresnet1d50": "Supervised CNN", "hubert_small": "HuBERT-ECG",
       "ecgfounder": "ECGFounder", "st_mem": "ST-MEM"}
DSN = {"ptbxl": "PTB-XL", "chapman": "Chapman-Shaoxing"}
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
NOISE_LAB = {"bw": "Baseline wander", "em": "Electrode motion", "ma": "Muscle artefact",
             "white": "White noise", "pl50": "50 Hz mains", "pl60": "60 Hz mains"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(F / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", name)


def fam_df(ds):
    return pd.read_csv(T / f"families_{ds}.csv")


def get(df, scen, cond, fam):
    r = df[(df.scenario == scen) & (df.condition == cond) & (df.family == fam)]
    return r.iloc[0] if len(r) else None


def legend_handles(fams):
    return [plt.Line2D([], [], color=COL[f], marker=MRK[f], ls=LS[f], lw=1.6, ms=5,
                       label=LAB[f]) for f in fams]


# --------------------------------------------------------------------------- #
def fig1_design():
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 42)

    def box(x, y, w, h, title, body, fc="#f4f7fb"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fc, ec=INK2, lw=0.8))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=8,
                fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 6.6, body, ha="center", va="top", fontsize=6.0,
                color=INK, linespacing=1.35)

    def arrow(x0, x1, y):
        ax.annotate("", (x1, y), (x0, y), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))

    box(0.5, 4, 19, 34, "Data", "PTB-XL (12-lead, 500 Hz)\n21,388 records\n5 superclasses\n\n"
        "Chapman-Shaoxing\n10,221 records\n4 rhythm classes\n\nCinC 2017 (AliveCor)\n"
        "single-lead, 8,528 records")
    box(24, 4, 22, 34, "Wearable shifts", "Lead reduction\nlead I, lead II\n\n"
        "Noise (NSTDB / synthetic)\nbaseline wander,\nelectrode motion, muscle,\nmains, white\n"
        "SNR 12 / 6 / 0 dB\n\nBand-limiting\nlow-pass 40 / 25 / 15 Hz\n\nComposite: lead I + noise")
    box(50.5, 4, 21, 34, "Frozen models", "ECGFounder (12- & 1-lead)\nHuBERT-ECG\nST-MEM\n\n"
        "Supervised xresnet1d50\n(3 seeds)\nRandom convolution\n(5 seeds)\nHandcrafted features")
    box(76, 4, 23.5, 34, "Evaluation", "Logistic classifier:\n12-lead | 12-lead reused |\nlead-matched\n\n"
        "AUROC, sens/spec/PPV/NPV\n(threshold fixed on val.)\nCalibration (ECE, Brier)\n"
        "Sex / age gaps\nRanking stability\n\nPatient-grouped paired\nbootstrap (B = 1000)")
    for x0, x1 in ((20.3, 23.4), (46.8, 49.9), (72.3, 75.4)):
        arrow(x0, x1, 21)
    save(fig, "fig1_study_design")


# --------------------------------------------------------------------------- #
def fig2_single_lead():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, ds in zip(axes, ("ptbxl", "chapman")):
        df = fam_df(ds)
        fams = [f for f in FAM if get(df, "12lead", "clean", f) is not None]
        x = np.arange(len(fams))
        w = 0.19
        series = [("naive", "leadI", "Lead I, reused", 0.45), ("matched", "leadI", "Lead I, matched", 1.0),
                  ("naive", "leadII", "Lead II, reused", 0.45), ("matched", "leadII", "Lead II, matched", 1.0)]
        for j, (scen, cond, lab, alpha) in enumerate(series):
            for i, f in enumerate(fams):
                r = get(df, scen, cond, f)
                if r is None:
                    continue
                xi = x[i] + (j - 1.5) * w
                hatch = "////" if "II" in cond else None
                ax.bar(xi, r.auroc - 0.4, w * 0.9, bottom=0.4, color=COL[f], alpha=alpha,
                       hatch=hatch, edgecolor="white", lw=0.4)
                ax.plot([xi, xi], [r.auroc_lo, r.auroc_hi], color=INK, lw=0.7)
            ax.bar(np.nan, 0, color="#999999", alpha=alpha, hatch="////" if "II" in cond else None,
                   edgecolor="white", label=lab)
        for i, f in enumerate(fams):
            r = get(df, "12lead", "clean", f)
            ax.plot([x[i] - 2 * w, x[i] + 2 * w], [r.auroc] * 2, color=INK, lw=1.1, ls=":")
        ax.plot([], [], color=INK, lw=1.1, ls=":", label="Clean 12-lead")
        ax.set_xticks(x, [LAB[f] for f in fams], rotation=30, ha="right")
        ax.set_ylim(0.4, 1.0); ax.set_title(DSN[ds], fontsize=9, color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Macro AUROC (95% CI)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    save(fig, "fig2_single_lead")


# --------------------------------------------------------------------------- #
def snr_panels(ds, name):
    df = fam_df(ds)
    kinds = ["bw", "em", "ma", "white", "pl50", "lowpass"]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharey=True)
    fams = [f for f in FAM if get(df, "12lead", "clean", f) is not None
            and get(df, "12lead", f"em@{C.SNR_LEVELS_DB[0]}dB", f) is not None]
    for ax, k in zip(axes.flat, kinds):
        if k == "lowpass":
            xs = ["clean"] + [f"lowpass@{h}Hz" for h in C.LOWPASS_HZ]
            xt = ["none"] + [f"{h}" for h in C.LOWPASS_HZ]
            title, xl = "Low-pass filtering", "Cut-off (Hz)"
        else:
            xs = ["clean"] + [f"{k}@{s}dB" for s in C.SNR_LEVELS_DB]
            xt = ["clean"] + [str(s) for s in C.SNR_LEVELS_DB]
            title, xl = NOISE_LAB[k], "SNR (dB)"
        for f in fams:
            rr = [get(df, "12lead", c, f) for c in xs]
            if any(r is None for r in rr):
                continue
            y = [r.auroc for r in rr]
            ax.fill_between(range(len(xs)), [r.auroc_lo for r in rr], [r.auroc_hi for r in rr],
                            color=COL[f], alpha=0.12, lw=0)
            ax.plot(range(len(xs)), y, color=COL[f], marker=MRK[f], ls=LS[f], lw=1.6, ms=4.5,
                    markeredgecolor="white", markeredgewidth=0.6)
        ax.set_xticks(range(len(xs)), xt)
        ax.set_title(title, fontsize=8.5, color=INK); ax.set_xlabel(xl, fontsize=7.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("Macro AUROC")
    fig.legend(handles=legend_handles(fams), loc="lower center", ncol=len(fams),
               bbox_to_anchor=(0.5, -0.04), fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, name)


# --------------------------------------------------------------------------- #
def fig4_per_class():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [5, 4]})
    for ax, ds in zip(axes, ("ptbxl", "chapman")):
        df = pd.read_csv(T / f"all_conditions_{ds}.csv")
        classes = C.SUPERCLASSES if ds == "ptbxl" else C.CHAPMAN_CLASSES
        reps = [("handcrafted", "handcrafted", "handcrafted"),
                ("xresnet1d50", "xresnet1d50", "xresnet1d50"),
                ("hubert_small", "hubert_small", "hubert_small"),
                ("ecgfounder", "ecgfounder_12lead", "ecgfounder_1lead"),
                ("st_mem", "st_mem", "st_mem")]
        n = len(reps)
        for j, (f, e12, e1) in enumerate(reps):
            a = df[(df.scenario == "12lead") & (df.condition == "clean") & (df.encoder == e12)]
            b = df[(df.scenario == "matched") & (df.condition == "leadI") & (df.encoder == e1)]
            if not len(a) or not len(b):
                continue
            pa = np.array(eval(a.iloc[0].per_class_auroc)); pb = np.array(eval(b.iloc[0].per_class_auroc))
            xs = np.arange(len(classes)) + (j - (n - 1) / 2) * 0.15
            ax.vlines(xs, pb, pa, color=COL[f], lw=1.2)
            ax.scatter(xs, pa, s=16, color="white", edgecolor=COL[f], lw=1.1, zorder=3, marker=MRK[f])
            ax.scatter(xs, pb, s=16, color=COL[f], zorder=3, marker=MRK[f])
        ax.set_xticks(range(len(classes)), classes)
        ax.set_title(DSN[ds], fontsize=9, color=INK); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("AUROC (open: 12-lead, filled: lead I)")
    fams = [r[0] for r in reps]
    fig.legend(handles=legend_handles(fams), loc="lower center", ncol=5, fontsize=7,
               bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig4_per_class")


# --------------------------------------------------------------------------- #
def fig5_reliability():
    with open(C.PREDICTIONS_DIR / "ptbxl.pkl", "rb") as fh:
        P = pickle.load(fh)
    Y = P["Yte"]
    reps = [("xresnet1d50", "xresnet1d50", "xresnet1d50"), ("hubert_small", "hubert_small", "hubert_small"),
            ("ecgfounder", "ecgfounder_12lead", "ecgfounder_1lead")]
    panels = [(("12lead", "clean"), 1, "Clean 12-lead"), (("matched", "leadI"), 2, "Lead I (lead-matched classifier)"),
              (("12lead", "ma@6dB"), 1, "12-lead + muscle artefact 6 dB")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, ((scen, cond), which, title) in zip(axes, panels):
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=":")
        for f, e12, e1 in reps:
            enc = e1 if which == 2 else e12
            d = P["preds"].get((scen, cond), {}).get(enc)
            if d is None:
                continue
            Pp = d[0]
            conf, acc, _ = M.reliability_curve(Y.ravel(), Pp.ravel())
            e = M.macro_ece(Y, Pp)
            ax.plot(conf, acc, color=COL[f], marker=MRK[f], ls=LS[f], lw=1.4, ms=3.5,
                    label=f"{LAB[f]} (ECE {e:.3f})")
        ax.set_title(title, fontsize=8, color=INK); ax.set_xlabel("Predicted probability")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(fontsize=6, loc="upper left")
    axes[0].set_ylabel("Observed frequency")
    save(fig, "fig5_reliability_ptbxl")


# --------------------------------------------------------------------------- #
def family_of(enc):
    for f in FAM:
        if enc.startswith(f) or (f == "ecgfounder" and enc.startswith("ecgfounder")):
            return f
    return None


def fig6_cinc():
    ct = pd.read_csv(T / "cinc2017_af.csv")
    ct["family"] = [family_of(e) for e in ct.encoder]
    ct = ct[ct.family.notna()]
    # ECGFounder: naive -> 12-lead checkpoint, matched/in-device -> 1-lead checkpoint
    keep = ~((ct.family == "ecgfounder") & (((ct.encoder == "ecgfounder_1lead") & (ct.scenario == "chapman->naive")) |
                                          ((ct.encoder == "ecgfounder_12lead") & (ct.scenario != "chapman->naive"))))
    ct = ct[keep & ~ct.encoder.str.contains("hubert_small_")]
    g = ct.groupby(["family", "scenario"]).mean(numeric_only=True).reset_index()
    scen = [("chapman->naive", "Chapman 12-lead classifier reused", 0.45), ("chapman->matched", "Chapman lead-I classifier", 1.0),
            ("in-device 5-fold CV", "In-device ceiling (5-fold CV)", None)]
    fams = [f for f in FAM if f in set(g.family)]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [3, 2, 2]})
    x = np.arange(len(fams)); w = 0.26
    ax = axes[0]
    for j, (s, lab, alpha) in enumerate(scen):
        for i, f in enumerate(fams):
            r = g[(g.family == f) & (g.scenario == s)]
            if not len(r):
                continue
            r = r.iloc[0]
            xi = x[i] + (j - 1) * w
            if alpha is None:
                ax.bar(xi, r.auroc - 0.4, w * 0.9, bottom=0.4, color="white", edgecolor=COL[f], lw=1)
            else:
                ax.bar(xi, r.auroc - 0.4, w * 0.9, bottom=0.4, color=COL[f], alpha=alpha, edgecolor="white", lw=0.4)
            ax.plot([xi, xi], [r.auroc_lo, r.auroc_hi], color=INK, lw=0.7)
    ax.bar(np.nan, 0, color="#999", alpha=0.45, label=scen[0][1])
    ax.bar(np.nan, 0, color="#999", label=scen[1][1])
    ax.bar(np.nan, 0, color="white", edgecolor="#999", label=scen[2][1])
    ax.set_xticks(x, [LAB[f] for f in fams], rotation=30, ha="right"); ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("AF vs normal AUROC")
    h6, l6 = ax.get_legend_handles_labels()
    ax.set_title("Discrimination", fontsize=8.5, color=INK); ax.grid(axis="x", visible=False)
    mt = g[g.scenario == "chapman->matched"].set_index("family")
    for ax, (m1, m2, title) in zip(axes[1:], (("sens", "spec", "Sens. / spec. at Chapman threshold"),
                                               ("flag_rate_noisy", "flag_rate_other", "AF flag rate, non-AF strips"))):
        for i, f in enumerate(fams):
            if f not in mt.index:
                continue
            ax.scatter(i, mt.loc[f, m1], color=COL[f], marker=MRK[f], s=24, zorder=3)
            ax.scatter(i, mt.loc[f, m2], color="white", edgecolor=COL[f], marker=MRK[f], s=24, zorder=3)
            ax.vlines(i, min(mt.loc[f, m1], mt.loc[f, m2]), max(mt.loc[f, m1], mt.loc[f, m2]),
                      color=COL[f], lw=1)
        ax.set_xticks(range(len(fams)), [LAB[f] for f in fams], rotation=30, ha="right")
        ax.set_ylim(0, 1); ax.set_title(title, fontsize=8, color=INK); ax.grid(axis="x", visible=False)
    axes[1].text(0.02, 0.03, "filled: sensitivity  open: specificity", transform=axes[1].transAxes,
                 fontsize=6, color=INK2)
    axes[2].text(0.02, 0.93, "filled: noisy (~)  open: other rhythm", transform=axes[2].transAxes,
                 fontsize=6, color=INK2)
    fig.legend(h6, l6, fontsize=6.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig6_cinc2017_af")


# --------------------------------------------------------------------------- #
def figS_rank():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharex=True)
    for ax, ds in zip(axes, ("ptbxl", "chapman")):
        rk = pd.read_csv(T / f"rank_stability_{ds}.csv")
        rk["lab"] = rk.scenario.str.replace("12lead", "12L") + ": " + rk.condition
        rk = rk.sort_values("kendall_tau")
        ax.barh(rk.lab, rk.kendall_tau, color="#257de0", height=0.7)
        ax.set_title(DSN[ds], fontsize=9, color=INK); ax.set_xlim(-1, 1)
        ax.tick_params(axis="y", labelsize=5); ax.axvline(0, color=INK2, lw=0.6)
        ax.set_xlabel("Kendall τ vs clean ranking")
    fig.tight_layout()
    save(fig, "figS1_rank_agreement")


def figS_hubert():
    rows = []
    for ds in ("ptbxl", "chapman"):
        df = pd.read_csv(T / f"all_conditions_{ds}.csv")
        for enc, lab in (("hubert_small", "Repo default"), ("hubert_small_zero", "Zero-fill"),
                         ("hubert_small_leadpool", "Lead-pooled")):
            for scen in ("naive", "matched"):
                r = df[(df.encoder == enc) & (df.scenario == scen) & (df.condition == "leadI")]
                if len(r):
                    rows.append((ds, lab, scen, *r.iloc[0][["auroc", "auroc_lo", "auroc_hi"]]))
    if not rows:
        return
    d = pd.DataFrame(rows, columns=["ds", "mode", "scen", "auroc", "lo", "hi"])
    fig, axes = plt.subplots(1, 2, figsize=(6, 2.6), sharey=True)
    for ax, ds in zip(axes, ("ptbxl", "chapman")):
        s = d[d.ds == ds]
        modes = list(dict.fromkeys(s["mode"]))
        for j, (scen, a) in enumerate((("naive", 0.45), ("matched", 1.0))):
            for i, m in enumerate(modes):
                r = s[(s["mode"] == m) & (s.scen == scen)]
                if len(r):
                    r = r.iloc[0]
                    ax.bar(i + (j - 0.5) * 0.35, r.auroc - 0.4, 0.32, bottom=0.4, color=COL["hubert_small"],
                           alpha=a, edgecolor="white",
                           label={"naive": "12-lead classifier reused", "matched": "lead-I classifier"}[scen] if i == 0 else None)
                    ax.plot([i + (j - 0.5) * 0.35] * 2, [r.lo, r.hi], color=INK, lw=0.7)
        ax.set_xticks(range(len(modes)), modes); ax.set_ylim(0.4, 1)
        ax.set_title(DSN[ds], fontsize=9, color=INK); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Lead-I macro AUROC"); axes[1].legend(fontsize=6.5)
    fig.tight_layout()
    save(fig, "figS3_hubert_missing_lead")


def main():
    steps = [fig1_design, fig2_single_lead, lambda: snr_panels("ptbxl", "fig3_snr_ptbxl"),
             fig4_per_class, fig5_reliability, fig6_cinc, figS_rank,
             lambda: snr_panels("chapman", "figS2_snr_chapman"), figS_hubert]
    for s in steps:
        try:
            s()
        except FileNotFoundError as e:
            print("skip:", e)


if __name__ == "__main__":
    main()
