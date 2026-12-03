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

    # family level (seed means), ranking vs the clean 12-lead rankings
    from scipy.stats import kendalltau
    fam_enc = {"handcrafted": ["handcrafted"],
               "random_conv": ["random_conv", "random_conv_s7", "random_conv_s21", "random_conv_s2024",
                               "random_conv_s31337"],
               "xresnet1d50": ["xresnet1d50", "xresnet1d50_s7", "xresnet1d50_s21"],
               "hubert_small": ["hubert_small"], "st_mem": ["st_mem"]}
    md.append("\n### CinC family level (seed means; ECGFounder: 12-lead model for reused, "
              "1-lead model for lead-matched, both for in-device)\n")
    rows, fam_auc = [], {}
    for scen in ("chapman->naive", "chapman->matched", "in-device 5-fold CV"):
        for f in FAM:
            encs = fam_enc.get(f) or (["ecgfounder_12lead"] if scen == "chapman->naive" else
                                      ["ecgfounder_1lead"] if scen == "chapman->matched" else
                                      ["ecgfounder_1lead", "ecgfounder_12lead"])
            sub = ct[(ct.scenario == scen) & ct.encoder.isin(encs)]
            if not len(sub):
                continue
            fam_auc[(scen, f)] = sub.auroc.mean()
            rows.append([scen, LAB[f], ", ".join(sub.encoder), f3(sub.auroc.mean()),
                         f"{f3(sub.auroc.min())}–{f3(sub.auroc.max())}", f3(sub.ece.mean()),
                         f3(sub.sens.mean()) if "sens" in sub else "–",
                         f3(sub.spec.mean()) if "spec" in sub else "–",
                         f3(sub.flag_rate_noisy.mean()), f3(sub.flag_rate_other.mean())])
    md.append(table(rows, ["Scenario", "Family", "Encoders", "AUROC mean", "range", "ECE", "Sens",
                           "Spec", "AF flag noisy", "AF flag other"]))
    for ds in ("chapman", "ptbxl"):
        fd = pd.read_csv(T / f"families_{ds}.csv")
        for scen in ("chapman->matched", "in-device 5-fold CV"):
            fs = [f for f in FAM if (scen, f) in fam_auc and fam_row(fd, "12lead", "clean", f) is not None]
            tau = kendalltau([fam_row(fd, "12lead", "clean", f).auroc for f in fs],
                             [fam_auc[(scen, f)] for f in fs]).statistic
            order = " > ".join(sorted(fs, key=lambda f: -fam_auc[(scen, f)]))
            md.append(f"\n- Kendall tau, {scen} vs clean 12-lead {ds}: {tau:.2f} ({order})")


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
    table1_tex()
    supp_tables_tex()



# --------------------------------------------------------------------------- #
# LaTeX Table 1 for the manuscript (generated, never hand-edited)
# --------------------------------------------------------------------------- #
TEX_LAB = {"handcrafted": "Handcrafted features", "random_conv": "Random convolution$^a$",
           "xresnet1d50": "Supervised CNN$^b$", "hubert_small": "HuBERT-ECG",
           "ecgfounder": "ECGFounder$^c$", "st_mem": "ST-MEM"}


def table1_tex():
    cols = [("12lead", "clean"), ("naive", "leadI"), ("matched", "leadI"), ("matched", "leadII")]
    rows = []
    for ds, name in (("ptbxl", "PTB-XL"), ("chapman", "Chapman-Shaoxing")):
        p = T / f"families_{ds}.csv"
        if not p.exists():
            continue
        fd = pd.read_csv(p)
        rows.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{name}}}}} \\\\")
        best = {c: max((fam_row(fd, *c, f).auroc for f in FAM if fam_row(fd, *c, f) is not None))
                for c in cols}
        for f in FAM:
            cells = []
            for c in cols:
                r = fam_row(fd, *c, f)
                if r is None:
                    cells.append("--")
                    continue
                v = f"{r.auroc:.3f}"
                v = f"\\textbf{{{v}}}" if abs(r.auroc - best[c]) < 5e-4 else v
                cells.append(f"{v} \\footnotesize({r.auroc_lo:.3f}--{r.auroc_hi:.3f})")
            rows.append(f"\\quad {TEX_LAB[f]} & " + " & ".join(cells) + " \\\\")
        rows.append("\\addlinespace")
    body = "\n".join(rows)
    tex = r"""\begin{table}[t]
\centering
\footnotesize
\caption{Macro-averaged AUROC (95\% CI) on clean 12-lead input, on lead~I with the 12-lead
classifier reused, and on lead~I or lead~II with a classifier developed on that lead. The best
model in each column is in bold.}
\label{tab:main}
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
 & Clean 12-lead & Lead I, reused & Lead I, matched & Lead II, matched \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}

\vspace{2pt}\raggedright\footnotesize
$^a$Mean of five random seeds. $^b$xresnet1d50 trained on PTB-XL; mean of three seeds.
$^c$12-lead model for 12-lead input and reused classifiers; single-lead model for
lead-matched classifiers.
\end{table}
"""
    out = C.TABLES_DIR / "table1.tex"
    out.write_text(tex)
    print("wrote", out)



# --------------------------------------------------------------------------- #
# Supplementary LaTeX tables (generated, never hand-edited)
# --------------------------------------------------------------------------- #
DSN = {"ptbxl": "PTB-XL", "chapman": "Chapman-Shaoxing"}
SHORT = {"handcrafted": "Hand.", "random_conv": "Rand.\\ conv.", "xresnet1d50": "Sup.\\ CNN",
         "hubert_small": "HuBERT", "ecgfounder": "ECGF.", "st_mem": "ST-MEM"}
SCN = {"12lead": "12-lead", "naive": "reused", "matched": "matched"}
ENC_SHORT = {"handcrafted": "Handcrafted", "random_conv": "Rand.\\ conv.", "xresnet1d50": "Sup.\\ CNN",
             "hubert_small": "HuBERT", "ecgfounder_12lead": "ECGF. 12-lead", "ecgfounder_1lead": "ECGF. 1-lead",
             "st_mem": "ST-MEM"}
REP = {"handcrafted": "handcrafted", "random_conv": "random_conv", "xresnet1d50": "xresnet1d50",
       "hubert_small": "hubert_small", "st_mem": "st_mem"}


def _tex(x):
    return x.replace("#", "\\#").replace("+", "\\,+\\,").replace("@", " ")


def _cond_order(df):
    order = {"12lead": 0, "naive": 1, "matched": 2}
    keys = df[["scenario", "condition"]].drop_duplicates()
    keys = keys[~keys.condition.str.contains("#")]
    keys["o"] = keys.scenario.map(order)
    def key(c):
        import re
        m = re.search(r"(\d+)(dB|Hz)$", c)
        return (c != "clean", not (c.startswith("lead") and "+" not in c), c.split("@")[0],
                -int(m.group(1)) if m else 0, c)
    keys["c"] = keys.condition.map(key)
    keys = keys.sort_values("c").sort_values("o", kind="stable")
    return [tuple(k) for k in keys[["scenario", "condition"]].values]


def supp_tables_tex():
    out, n = [], 3
    for ds in ("ptbxl", "chapman"):
        p = T / f"families_{ds}.csv"
        if not p.exists():
            continue
        fd = pd.read_csv(p)
        fams = [f for f in FAM if (fd.family == f).any()]
        rows = []
        for scen, cond in _cond_order(fd):
            cells = []
            for f in fams:
                r = fam_row(fd, scen, cond, f)
                cells.append("--" if r is None else f"{r.auroc:.3f}")
            rows.append(f"{SCN[scen]} & {_tex(cond)} & " + " & ".join(cells) + " \\\\")
        out.append(
            f"\\begin{{longtable}}{{ll{'c' * len(fams)}}}\n"
            f"\\caption{{{DSN[ds]}: macro AUROC of each model family in every condition "
            f"(95\\% CIs in the repository table \\texttt{{families\\_{ds}.csv}}). Reused: 12-lead "
            f"classifier applied unchanged; matched: classifier developed on the same lead(s). "
            f"Random convolution: mean of five seeds; supervised CNN: mean of three seeds.}}"
            f"\\label{{tab:s_auroc_{ds}}}\\\\\n\\toprule\nClassifier & Condition & "
            + " & ".join(SHORT[f] for f in fams) + " \\\\\n\\midrule\n\\endhead\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{longtable}\n")
        n += 1
    for ds in ("ptbxl", "chapman"):
        p = T / f"all_conditions_{ds}.csv"
        if not p.exists():
            continue
        ad = pd.read_csv(p)
        sel = [("12lead", "clean"), ("12lead", "em@6dB"), ("12lead", "ma@6dB"), ("12lead", "white@6dB"),
               ("12lead", "lowpass@25Hz"), ("naive", "leadI"), ("matched", "leadI"),
               ("matched", "leadI+em@12dB"), ("matched", "leadI+ma@12dB"), ("matched", "leadII")]
        rows = []
        for scen, cond in sel:
            cells = []
            for f in FAM:
                enc = REP.get(f) or ("ecgfounder_1lead" if scen == "matched" else "ecgfounder_12lead")
                r = ad[(ad.scenario == scen) & (ad.condition == cond) & (ad.encoder == enc)]
                cells.append(("--", "") if not len(r) else
                             (f"{r.ece.iloc[0]:.3f}",
                              f"\\tiny({r.ece_lo.iloc[0]:.3f}--{r.ece_hi.iloc[0]:.3f})"))
            rows.append(f"{SCN[scen]} & {_tex(cond)} & " + " & ".join(c[0] for c in cells) + " \\\\")
            rows.append(" & & " + " & ".join(c[1] for c in cells) + " \\\\[2pt]")
        out.append(
            "\\begin{table}[!htbp]\\centering\\small\\setlength{\\tabcolsep}{4pt}\n"
            f"\\caption{{{DSN[ds]}: expected calibration error (95\\% CI, bias-corrected percentile "
            f"bootstrap) in selected conditions. Seed 1234 for random convolution and the supervised "
            f"CNN.}}\\label{{tab:s_ece_{ds}}}\n"
            f"{{\n\\begin{{tabular}}{{ll{'c' * len(FAM)}}}\n\\toprule\nClassifier & Condition & "
            + " & ".join(SHORT[f] for f in FAM) + " \\\\\n\\midrule\n" + "\n".join(rows)
            + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    fr = [pd.read_csv(T / f"fairness_{ds}.csv") for ds in ("ptbxl", "chapman")
          if (T / f"fairness_{ds}.csv").exists()]
    if fr:
        fa = pd.concat(fr)
        rows = [f"{ {'ptbxl': 'PTB-XL', 'chapman': 'Chapman'}[r.dataset]} & {SCN[r.scenario]} {_tex(r.condition)} & "
                f"{_tex(ENC_SHORT.get(r.encoder, r.encoder))} & {r.attribute} & {r.gap_clean:+.3f} & "
                f"{r.gap_shift:+.3f} & {r.delta_gap:+.3f} ({r.delta_lo:+.3f} to {r.delta_hi:+.3f}) & "
                f"{r.p_holm:.2f} \\\\" for r in fa.itertuples()]
        out.append(
            "\\clearpage\n{\\scriptsize\\setlength{\\tabcolsep}{2pt}\n\\begin{longtable}{lllcccc c}\n"
            "\\caption{Subgroup analysis. Gap = AUROC(female) $-$ AUROC(male) for sex and "
            "AUROC($\\geq$60 y) $-$ AUROC($<$60 y) for age, on clean 12-lead input and after the "
            "shift; $\\Delta$gap = shifted $-$ clean (paired bootstrap 95\\% CI); $p$ Holm-adjusted "
            "within each database. Only conditions in which the model retained AUROC $\\geq$0.70 "
            "were tested.}\\label{tab:s_subgroup}\\\\\n\\toprule\n"
            "Database & Condition & Encoder & Attribute & Gap clean & Gap shifted & "
            "$\\Delta$gap (95\\% CI) & $p_\\mathrm{Holm}$ \\\\\n\\midrule\n\\endhead\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{longtable}}\n")
    path = C.TABLES_DIR / "supp_tables.tex"
    path.write_text("\n".join(out))
    print("wrote", path)


if __name__ == "__main__":
    main()
