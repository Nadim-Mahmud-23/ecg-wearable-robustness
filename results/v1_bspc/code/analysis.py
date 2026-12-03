"""
Analysis stage: turn cached predictions into CSV tables and figures, all with
bootstrap confidence intervals and statistical rank-flip probabilities.

Consumes a pipeline.PredictionSet (probability matrices per condition/encoder)
and never re-embeds anything. All CIs are patient-grouped percentile bootstraps.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C
from . import metrics, bootstrap
from .corruptions import iter_corruption_configs


# --------------------------------------------------------------------------- #
# Bootstrap driver (computed once, reused by every table/figure)
# --------------------------------------------------------------------------- #
def run_bootstrap(ps, B: int = C.BOOTSTRAP_B, seed: int = C.SEED,
                  verbose: bool = True) -> dict:
    """Bootstrap every condition once. Returns {cond: bootstrap_condition(...)}.

    clean gets (auroc, auprc, ece); corruptions get (auroc, ece) -- the metrics
    the study reports with CIs -- plus auroc samples for rank-flip probabilities.
    """
    boots = {}
    conds = list(ps.preds.keys())
    for cond in conds:
        which = ("auroc", "auprc", "ece") if cond == "clean" else ("auroc", "ece")
        if verbose:
            print(f"    bootstrap [{ps.dataset}] {cond} (B={B}) ...")
        boots[cond] = bootstrap.bootstrap_condition(
            ps.Yte, ps.preds[cond], ps.patient_te, which=which, B=B, seed=seed)
    return boots


def _enc_order(ps):
    """Encoders sorted best->worst by clean AUROC (stable display order)."""
    return [e for e, _ in sorted(ps.clean_scores.items(),
                                 key=lambda kv: -kv[1])]


# --------------------------------------------------------------------------- #
# 1. clean_performance
# --------------------------------------------------------------------------- #
def clean_performance_table(ps, boots) -> pd.DataFrame:
    b = boots["clean"]
    rows = []
    for e in _enc_order(ps):
        r = {"encoder": e}
        for m in ("auroc", "auprc", "ece"):
            mean, lo, hi = b[e][m]
            r[m] = round(ps.clean_results[e][m], 4)
            r[f"{m}_lo"] = round(lo, 4)
            r[f"{m}_hi"] = round(hi, 4)
        rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 2. corruption_sweep
# --------------------------------------------------------------------------- #
def corruption_sweep_table(ps, boots) -> pd.DataFrame:
    rows = []
    for cond in ps.preds:
        if cond == "clean":
            continue
        cname, sev = cond.split("@")
        b = boots[cond]
        for e in ps.clean_scores:
            yp = ps.preds[cond][e]
            au = metrics.macro_auroc(ps.Yte, yp)
            ap = metrics.macro_auprc(ps.Yte, yp)
            ec = metrics.macro_ece(ps.Yte, yp)
            au_m, au_lo, au_hi = b[e]["auroc"]
            ec_m, ec_lo, ec_hi = b[e]["ece"]
            rows.append(dict(
                corruption=cname, severity=sev, encoder=e, config=cond,
                auroc=round(au, 4), auroc_lo=round(au_lo, 4), auroc_hi=round(au_hi, 4),
                auprc=round(ap, 4),
                ece=round(ec, 4), ece_lo=round(ec_lo, 4), ece_hi=round(ec_hi, 4),
                clean_auroc=round(ps.clean_scores[e], 4),
                delta_auroc=round(au - ps.clean_scores[e], 4)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 3. rank_stability (with bootstrap flip probabilities)
# --------------------------------------------------------------------------- #
def rank_stability_table(ps, boots) -> pd.DataFrame:
    clean_ranking = metrics.ranking_from_scores(ps.clean_scores)
    rows = []
    for cond in ps.preds:
        if cond == "clean":
            continue
        corr_scores = {e: metrics.macro_auroc(ps.Yte, ps.preds[cond][e])
                       for e in ps.clean_scores}
        ra = metrics.rank_agreement(ps.clean_scores, corr_scores)
        rf = bootstrap.rank_flip_stats(boots[cond]["_auroc_samples"], clean_ranking)
        row = dict(
            config=cond,
            kendall_tau=round(ra["kendall_tau"], 4),
            spearman=round(ra["spearman"], 4),
            inversions=ra["inversions"],
            clean_winner=clean_ranking[0],
            corrupt_winner=metrics.ranking_from_scores(corr_scores)[0],
            p_winner_changes=round(rf["p_winner_changes"], 4),
            p_ranking_changes=round(rf["p_ranking_changes"], 4),
        )
        # Headline pairwise probability, when both encoders are present.
        if ("handcrafted", "random_conv") in rf["p_pairwise"]:
            row["p_handcrafted_gt_random_conv"] = round(
                rf["p_pairwise"][("handcrafted", "random_conv")], 4)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["winner_changed"] = df["clean_winner"] != df["corrupt_winner"]
    return df.sort_values("kendall_tau").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 4. calibration
# --------------------------------------------------------------------------- #
def calibration_table(ps, boots) -> pd.DataFrame:
    sl_cond = "single_lead@applied"
    rows = []
    for e in _enc_order(ps):
        clean_m, clean_lo, clean_hi = boots["clean"][e]["ece"]
        r = {"encoder": e,
             "clean": round(ps.clean_results[e]["ece"], 4),
             "clean_lo": round(clean_lo, 4), "clean_hi": round(clean_hi, 4)}
        if sl_cond in boots:
            sl_m, sl_lo, sl_hi = boots[sl_cond][e]["ece"]
            r["single_lead"] = round(metrics.macro_ece(ps.Yte, ps.preds[sl_cond][e]), 4)
            r["single_lead_lo"] = round(sl_lo, 4)
            r["single_lead_hi"] = round(sl_hi, 4)
        # mean ECE across all corruption conditions (point estimate)
        eces = [metrics.macro_ece(ps.Yte, ps.preds[c][e])
                for c in ps.preds if c != "clean"]
        r["mean_all_corruptions"] = round(float(np.mean(eces)), 4)
        rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 5. fairness (sex + age gaps, clean vs single-lead, with CIs)
# --------------------------------------------------------------------------- #
def fairness_table(ps, B: int = C.BOOTSTRAP_B, seed: int = C.SEED) -> pd.DataFrame:
    sl_cond = "single_lead@applied"
    conditions = [("clean", "clean")]
    if sl_cond in ps.preds:
        conditions.append(("single_lead", sl_cond))
    rows = []
    for e in _enc_order(ps):
        for label, cond in conditions:
            yp = ps.preds[cond][e]
            sx = metrics.subgroup_auroc(ps.Yte, yp, ps.sex_te)
            ag = metrics.subgroup_auroc(ps.Yte, yp, ps.age_group_te)
            sx_m, sx_lo, sx_hi = bootstrap.bootstrap_gap(
                ps.Yte, yp, ps.sex_te, ps.patient_te, B=B, seed=seed)
            ag_m, ag_lo, ag_hi = bootstrap.bootstrap_gap(
                ps.Yte, yp, ps.age_group_te, ps.patient_te, B=B, seed=seed)
            rows.append(dict(
                encoder=e, condition=label,
                sex_gap=round(sx["gap"], 4),
                sex_gap_lo=round(sx_lo, 4), sex_gap_hi=round(sx_hi, 4),
                age_gap=round(ag["gap"], 4),
                age_gap_lo=round(ag_lo, 4), age_gap_hi=round(ag_hi, 4)))
    return pd.DataFrame(rows)


# =========================================================================== #
# Figures
# =========================================================================== #
def fig_data_summary(Y, meta, class_names, path):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
    ax[0].bar(class_names, Y.mean(0)); ax[0].set_title("Label prevalence")
    ax[0].set_ylabel("fraction +"); ax[0].tick_params(axis="x", rotation=45)
    ax[1].hist(meta["age"], bins=30); ax[1].set_title("Age"); ax[1].set_xlabel("years")
    sc = meta["sex"].value_counts().sort_index()
    ax[2].bar([{0: "male", 1: "female"}.get(i, str(i)) for i in sc.index], sc.values)
    ax[2].set_title("Sex")
    plt.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig_robustness_heatmap(ps, sweep_df, path):
    order = _enc_order(ps)
    pivot = sweep_df.pivot(index="encoder", columns="config", values="auroc").loc[order]
    fig, ax = plt.subplots(figsize=(1.8 + 0.7 * pivot.shape[1], 1.6 + 0.6 * pivot.shape[0]))
    im = ax.imshow(pivot.values, aspect="auto", cmap="viridis", vmin=0.5, vmax=1.0)
    ax.set_xticks(range(pivot.shape[1])); ax.set_xticklabels(pivot.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(pivot.shape[0])); ax.set_yticklabels(pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v < 0.8 else "black")
    ax.set_title("Macro AUROC under wearable-style corruptions")
    fig.colorbar(im, ax=ax, fraction=0.025)
    plt.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig_rank_stability(rank_df, path):
    fig, ax = plt.subplots(figsize=(1.8 + 0.5 * len(rank_df), 3.4))
    colors = ["#c0392b" if c < 1.0 else "#7f8c8d" for c in rank_df["kendall_tau"]]
    ax.bar(range(len(rank_df)), rank_df["kendall_tau"], color=colors)
    ax.axhline(1.0, ls="--", c="green", lw=1, label="perfect agreement")
    ax.set_xticks(range(len(rank_df))); ax.set_xticklabels(rank_df["config"], rotation=90, fontsize=8)
    ax.set_ylabel("Kendall tau vs clean ranking"); ax.set_ylim(-1.05, 1.12); ax.legend()
    ax.set_title("Does the encoder ranking survive the shift? (lower = more reordering)")
    plt.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig_calibration(cal_df, path):
    cols = [c for c in ["clean", "single_lead", "mean_all_corruptions"] if c in cal_df.columns]
    plot_df = cal_df.set_index("encoder")[cols]
    ax = plot_df.plot.bar(figsize=(2.8 + 1.2 * len(plot_df), 3.6))
    ax.set_ylabel("macro ECE (lower = better)")
    ax.set_title("Calibration under distribution shift")
    plt.xticks(rotation=0); plt.tight_layout()
    ax.figure.savefig(path, bbox_inches="tight"); plt.close(ax.figure)


def fig_fairness(fair_df, path):
    piv = fair_df.pivot(index="encoder", columns="condition", values="sex_gap")
    ax = piv.plot.bar(figsize=(2.8 + 1.2 * len(piv), 3.6))
    ax.set_ylabel("sex AUROC gap (max - min)")
    ax.set_title("Fairness gap (sex): clean vs single-lead")
    plt.xticks(rotation=0); plt.tight_layout()
    ax.figure.savefig(path, bbox_inches="tight"); plt.close(ax.figure)


def fig_clean_auroc_ci(clean_df, path):
    """05: bar chart of clean AUROC per encoder with 95% CI error bars."""
    d = clean_df.copy()
    x = range(len(d))
    err = np.vstack([d["auroc"] - d["auroc_lo"], d["auroc_hi"] - d["auroc"]])
    fig, ax = plt.subplots(figsize=(2.6 + 1.1 * len(d), 3.8))
    ax.bar(x, d["auroc"], yerr=err, capsize=6, color="#2980b9", alpha=0.85)
    ax.set_xticks(list(x)); ax.set_xticklabels(d["encoder"], rotation=20, ha="right")
    ax.set_ylabel("clean macro AUROC"); ax.set_ylim(0.45, 1.0)
    for i, v in enumerate(d["auroc"]):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_title("Clean 12-lead AUROC with 95% bootstrap CI")
    plt.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig_rank_flip_bootstrap(ps, boots, path,
                            conds=("baseline_wander@moderate", "baseline_wander@severe")):
    """06: distribution of P(handcrafted > random_conv) for the headline inversion.

    Shows, per baseline-wander severity, the bootstrap distribution of the AUROC
    margin (handcrafted - random_conv) and annotates P(margin > 0).
    """
    present = [c for c in conds if c in boots
               and "handcrafted" in ps.clean_scores and "random_conv" in ps.clean_scores]
    if not present:
        # nothing to plot (encoders absent) -- emit a small placeholder
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.text(0.5, 0.5, "handcrafted / random_conv not both present",
                ha="center", va="center"); ax.axis("off")
        fig.savefig(path, bbox_inches="tight"); plt.close(fig); return

    fig, axes = plt.subplots(1, len(present), figsize=(4.4 * len(present), 3.6),
                             squeeze=False)
    for k, cond in enumerate(present):
        hs = np.array(boots[cond]["_auroc_samples"]["handcrafted"])
        rs = np.array(boots[cond]["_auroc_samples"]["random_conv"])
        margin = hs - rs
        p = float(np.mean(margin > 0))
        ax = axes[0][k]
        ax.hist(margin, bins=40, color="#8e44ad", alpha=0.8)
        ax.axvline(0, ls="--", c="k", lw=1)
        ax.set_title(f"{cond}\nP(handcrafted > random_conv) = {p:.3f}", fontsize=10)
        ax.set_xlabel("AUROC margin (handcrafted - random_conv)")
        ax.set_ylabel("bootstrap count")
    fig.suptitle("Is the baseline-wander rank inversion real or noise?", y=1.02)
    plt.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
