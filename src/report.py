"""
Results digest: every number quoted in the manuscript, generated from the CSV tables
(results/RESULTS_DIGEST.md).  Usage:  python -m src.report
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C

T = C.TABLES_DIR
FAM = ["handcrafted", "random_conv", "xresnet1d50", "hubert_small", "ecgfounder", "st_mem"]
LAB = {"handcrafted": "Handcrafted", "random_conv": "Random conv (5 seeds)",
       "xresnet1d50": "xresnet1d50 (3 seeds)", "hubert_small": "HuBERT-ECG",
       "ecgfounder": "ECGFounder", "st_mem": "ST-MEM"}


def f3(x):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def ci(r, a="auroc"):
    return f"{f3(r[a])} ({f3(r[a + '_lo'])}–{f3(r[a + '_hi'])})"


def dci(r):
    return f"{r.delta:+.3f} ({r.delta_lo:+.3f} to {r.delta_hi:+.3f})"


def table(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def fam_row(df, scen, cond, f):
    r = df[(df.scenario == scen) & (df.condition == cond) & (df.family == f)]
    return r.iloc[0] if len(r) else None


def section_dataset(ds, md):
    fd = pd.read_csv(T / f"families_{ds}.csv")
    ad = pd.read_csv(T / f"all_conditions_{ds}.csv")
    md.append(f"\n## {ds}\n")

    # 1. clean + single lead
    rows = []
    for f in FAM:
        c = fam_row(fd, "12lead", "clean", f)
        if c is None:
            continue
        row = [LAB[f], ci(c)]
        for scen, cond in (("naive", "leadI"), ("matched", "leadI"), ("naive", "leadII"),
                           ("matched", "leadII")):
            r = fam_row(fd, scen, cond, f)
            row.append("–" if r is None else f"{ci(r)}; Δ {dci(r)}")
        if f in ("random_conv", "xresnet1d50"):
            row[0] += f" [clean seed range {c.seed_min:.3f}–{c.seed_max:.3f}]"
        rows.append(row)
    md.append("### Clean 12-lead and single-lead macro AUROC (95% CI); Δ vs own clean 12-lead\n")
    md.append(table(rows, ["Family", "Clean 12-lead", "Naive lead I", "Matched lead I",
                           "Naive lead II", "Matched lead II"]))

    # 2. composites
    rows = []
    for f in FAM:
        row = [LAB[f]]
        for cond in [f"{l}+{k}@{s}dB" for l, k, s in C.COMPOSITE]:
            r = fam_row(fd, "matched", cond, f)
            row.append("–" if r is None else ci(r))
        rows.append(row)
    md.append("\n### Matched lead I + noise\n")
    md.append(table(rows, ["Family"] + [f"{l}+{k}@{s}dB" for l, k, s in C.COMPOSITE]))

    # 3. noise grid
    rows = []
    conds = [f"{k}@{s}dB" for k in C.NOISE_TYPES for s in C.SNR_LEVELS_DB] + \
            [f"lowpass@{h}Hz" for h in C.LOWPASS_HZ]
    for cond in conds:
        row = [cond]
        for f in FAM:
            r = fam_row(fd, "12lead", cond, f)
            row.append("–" if r is None else f"{r.auroc:.3f} ({r.delta:+.3f})")
        rows.append(row)
    md.append("\n### 12-lead noise / low-pass: AUROC (Δ vs clean)\n")
    md.append(table(rows, ["Condition"] + [LAB[f] for f in FAM]))

    # 4. rankings
    rk = pd.read_csv(T / f"rank_stability_{ds}.csv")
    md.append("\n### Rank agreement with clean 12-lead ranking\n")
    md.append(table([[r.scenario, r.condition, f"{r.kendall_tau:.2f}", r.inversions, r.top,
                      f"{r.p_top_changes:.2f}", r.ranking] for r in rk.itertuples()],
                    ["Scenario", "Condition", "τ", "Inversions", "Top", "P(top≠clean top)",
                     "Ranking"]))
    md.append(f"\nMedian τ: 12-lead noise {rk[rk.scenario == '12lead'].kendall_tau.median():.2f}; "
              f"naive {rk[rk.scenario == 'naive'].kendall_tau.median():.2f}; "
              f"matched {rk[rk.scenario == 'matched'].kendall_tau.median():.2f}")

    # 5. calibration + operating point, per encoder
    rows = []
    for enc in ["handcrafted", "random_conv", "xresnet1d50", "hubert_small", "ecgfounder_12lead",
                "ecgfounder_1lead", "st_mem"]:
        for scen, cond in (("12lead", "clean"), ("naive", "leadI"), ("matched", "leadI"),
                           ("12lead", "em@6dB"), ("12lead", "ma@6dB")):
            r = ad[(ad.encoder == enc) & (ad.scenario == scen) & (ad.condition == cond)]
            if len(r):
                r = r.iloc[0]
                rows.append([enc, scen, cond, f3(r.auroc), ci(r, "ece"), f3(r.brier), f3(r.sens),
                             f3(r.spec), f3(r.ppv), f3(r.npv)])
    md.append("\n### Calibration and operating point (validation-fixed threshold; macro)\n")
    md.append(table(rows, ["Encoder", "Scenario", "Cond", "AUROC", "ECE (95% CI)", "Brier",
                           "Sens", "Spec", "PPV", "NPV"]))

    # 6. per-class
    classes = C.SUPERCLASSES if ds == "ptbxl" else C.CHAPMAN_CLASSES
    rows = []
    for enc, enc1 in (("handcrafted",) * 2, ("xresnet1d50",) * 2, ("hubert_small",) * 2,
                      ("ecgfounder_12lead", "ecgfounder_1lead"), ("st_mem",) * 2):
        a = ad[(ad.encoder == enc) & (ad.scenario == "12lead") & (ad.condition == "clean")]
        b = ad[(ad.encoder == enc1) & (ad.scenario == "matched") & (ad.condition == "leadI")]
        if len(a) and len(b):
            pa, pb = json.loads(a.iloc[0].per_class_auroc), json.loads(b.iloc[0].per_class_auroc)
            rows.append([enc1] + [f"{x:.3f}→{y:.3f}" for x, y in zip(pa, pb)])
    md.append("\n### Per-class AUROC, clean 12-lead → matched lead I\n")
    md.append(table(rows, ["Encoder"] + classes))

    # 7. noise realisations
    rows = []
    for enc in ad.encoder.unique():
        for k in C.REALISATION_TYPES:
            base = f"{k}@{C.REALISATION_SNR_DB}dB"
            v = ad[(ad.encoder == enc) & (ad.scenario == "12lead") &
                   (ad.condition.isin([base] + [f"{base}#r{i}" for i in
                                                range(1, C.N_EXTRA_REALISATIONS + 1)]))].auroc
            if len(v) == C.N_EXTRA_REALISATIONS + 1:
                rows.append([enc, base, f"{v.mean():.3f}", f"{v.std(ddof=1):.4f}",
                             f"{v.max() - v.min():.4f}"])
    md.append("\n### Noise-realisation variability (3 independent draws)\n")
    md.append(table(rows, ["Encoder", "Condition", "Mean AUROC", "SD", "Range"]))
    if rows:
        md.append(f"\nMax range across encoders: {max(float(r[4]) for r in rows):.4f}")

    # 8. HuBERT missing-lead ablation
    rows = []
    for enc in ("hubert_small", "hubert_small_zero", "hubert_small_leadpool"):
        row = [enc]
        for scen in ("naive", "matched"):
            r = ad[(ad.encoder == enc) & (ad.scenario == scen) & (ad.condition == "leadI")]
            row.append(ci(r.iloc[0]) if len(r) else "–")
        rows.append(row)
    md.append("\n### HuBERT-ECG missing-lead handling (lead I)\n")
    md.append(table(rows, ["Variant", "Naive", "Matched"]))

    # 9. fairness
    fr = pd.read_csv(T / f"fairness_{ds}.csv")
    md.append("\n### Signed subgroup gap (female−male; age ≥60 − <60) and its paired change; AUROC ≥ 0.70 only\n")
    if len(fr):
        md.append(table([[r.scenario, r.condition, r.encoder, r.attribute, f3(r.gap_clean),
                          f3(r.gap_shift), f"{r.delta_gap:+.3f} ({r.delta_lo:+.3f} to "
                          f"{r.delta_hi:+.3f})", f"{r.p_holm:.3f}", "yes" if r.significant else ""]
                         for r in fr.itertuples()],
                        ["Scenario", "Cond", "Encoder", "Attr", "Gap clean", "Gap shift",
                         "Δgap (95% CI)", "Holm p", "Sig"]))
        md.append(f"\nSignificant after Holm correction: {int(fr.significant.sum())} of {len(fr)}")


def section_cinc(md):
    p = T / "cinc2017_af.csv"
    if not p.exists():
        return
    ct = pd.read_csv(p)
    md.append("\n## CinC 2017 (AliveCor), AF vs normal\n")
    rows = [[r.encoder, r.scenario, ci(r._asdict()), f3(r.ece), f3(getattr(r, "sens", np.nan)),
             f3(getattr(r, "spec", np.nan)), f3(getattr(r, "ppv", np.nan)),
             f3(getattr(r, "flag_rate_noisy", np.nan)), f3(getattr(r, "flag_rate_other", np.nan))]
            for r in ct.itertuples()]
    md.append(table(rows, ["Encoder", "Scenario", "AUROC (95% CI)", "ECE", "Sens", "Spec", "PPV",
                           "AF flag rate noisy", "AF flag rate other"]))


def main():
    md = ["# Results digest (auto-generated by src/report.py; do not edit)\n"]
    sp = C.RESULTS_DIR / "summary_v2.json"
    if sp.exists():
        md.append("```json\n" + sp.read_text() + "\n```")
    for ds in ("ptbxl", "chapman"):
        if (T / f"families_{ds}.csv").exists():
            section_dataset(ds, md)
    section_cinc(md)
    out = C.RESULTS_DIR / "RESULTS_DIGEST.md"
    out.write_text("\n".join(md) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
