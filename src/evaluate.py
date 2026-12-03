"""
Evaluation (v2): probes, scenarios, paired patient-grouped bootstrap, tables.

Scenarios
---------
12lead   : probe trained on clean 12-lead embeddings, tested on clean / noisy 12-lead
naive    : the SAME 12-lead probe applied to single-lead input (lead I, lead II,
           lead I + noise) -- a 12-lead model deployed unchanged on a wearable
matched  : probe trained (and threshold fixed) on single-lead embeddings of the same
           lead, tested on that lead -- the clinically realistic single-lead pathway

Model families (ranking unit)
-----------------------------
handcrafted, random_conv (mean of 5 seeds), xresnet1d50 (mean of 3 seeds),
hubert_small, ecgfounder, st_mem.  For single-lead input each family uses its
authors' recommended pathway: ECGFounder -> dedicated single-lead checkpoint
(matched) / 12-lead checkpoint on zero-filled input (naive); ST-MEM -> native lead
embeddings; the others -> zero-filled 12-lead tensor.  raw_downsample is reported
as a floor and excluded from rankings.

Usage:  python -m src.evaluate [--B 1000]
"""
from __future__ import annotations

import argparse
import json
import pickle
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config as C
from . import corruptions as K
from . import data as D
from . import extract as X
from . import metrics as M
from .bootstrap import grouped_indices, ci
from .probes import LinearProbe

RC_SEEDS = ["random_conv", "random_conv_s7", "random_conv_s21", "random_conv_s2024",
            "random_conv_s31337"]
XR_SEEDS = ["xresnet1d50", "xresnet1d50_s7", "xresnet1d50_s21"]
GRID = ["handcrafted", "raw_downsample"] + RC_SEEDS + XR_SEEDS + ["hubert_small",
                                                                   "ecgfounder_12lead"]
LEAD_VARIANTS = ["hubert_small_zero", "hubert_small_leadpool", "ecgfounder_1lead", "st_mem"]
ALL_ENC = GRID + LEAD_VARIANTS
FAMILY_LABEL = {"handcrafted": "Handcrafted features", "random_conv": "Random convolution",
                "xresnet1d50": "Supervised CNN (xresnet1d50)", "hubert_small": "HuBERT-ECG",
                "ecgfounder": "ECGFounder", "st_mem": "ST-MEM",
                "raw_downsample": "Raw waveform (floor)"}


# --------------------------------------------------------------------------- #
# labels / metadata in extraction order
# --------------------------------------------------------------------------- #
def split_data(ds):
    Xa, Y, meta = D.LOADERS[ds]()
    sp = D.get_splits(meta)
    sp["train"] = sp["train"][X.probe_train_index(ds, len(sp["train"]))]
    out = {}
    for k, v in sp.items():
        v = np.sort(v)
        out[k] = (Y[v].astype(int), meta.iloc[v].reset_index(drop=True))
    return out


def available(ds, split, cond, enc):
    return X.exists(ds, split, cond, enc)


# --------------------------------------------------------------------------- #
# predictions
# --------------------------------------------------------------------------- #
def fit_probe(ds, enc, cfg, Ytr, Yva):
    cond = "clean" if cfg == "12lead" else cfg
    if not (available(ds, "train", cond, enc) and available(ds, "val", cond, enc)):
        return None
    return LinearProbe().fit(X.load(ds, "train", cond, enc), Ytr,
                             X.load(ds, "val", cond, enc), Yva)


def predictions(ds, sd):
    """{(scenario, cond): {enc: (P, thresholds)}} and probes {(enc, cfg): probe}."""
    Ytr, Yva = sd["train"][0], sd["val"][0]
    preds, probes = {}, {}
    # unique (embedding source, lead config) fits, run in parallel; the HuBERT variants
    # share their parent's 12-lead embeddings, so that probe is fitted once
    want = {}
    for enc in ALL_ENC:
        for cfg in ("12lead", "leadI", "leadII"):
            if enc == "ecgfounder_1lead" and cfg == "12lead":
                continue
            src = X.ALIAS_PARENT.get(enc, enc) if cfg == "12lead" else enc
            want[(enc, cfg)] = (src, cfg)
    uniq = sorted(set(want.values()))
    fitted = Parallel(n_jobs=6)(delayed(fit_probe)(ds, src, cfg, Ytr, Yva) for src, cfg in uniq)
    fitted = dict(zip(uniq, fitted))
    for key, sc in want.items():
        if fitted[sc] is not None:
            probes[key] = fitted[sc]
    for enc in ALL_ENC:
        p12 = probes.get((enc, "12lead"))
        if p12 is not None:
            for cond in ["clean"] + K.noise_conditions():
                if available(ds, "test", cond, enc):
                    preds.setdefault(("12lead", cond), {})[enc] = (
                        p12.predict_proba(X.load(ds, "test", cond, enc)), p12.thresholds)
        for cond in K.lead_conditions():
            if not available(ds, "test", cond, enc):
                continue
            E = X.load(ds, "test", cond, enc)
            head = cond.split("+")[0]
            if p12 is not None:
                preds.setdefault(("naive", cond), {})[enc] = (p12.predict_proba(E), p12.thresholds)
            pm = probes.get((enc, head))
            if pm is not None:
                preds.setdefault(("matched", cond), {})[enc] = (pm.predict_proba(E), pm.thresholds)
    return preds, probes


# --------------------------------------------------------------------------- #
# bootstrap summaries
# --------------------------------------------------------------------------- #
def _summ(Y, P, thr, idx_list, P_clean):
    point = dict(auroc=M.macro_auroc(Y, P), auprc=M.macro_auprc(Y, P), ece=M.macro_ece(Y, P),
                 brier=M.macro_brier(Y, P), **M.macro_operating_point(Y, P, thr))
    au_b = np.array([M.macro_auroc(Y[ix], P[ix]) for ix in idx_list])
    ece_b = np.array([M.macro_ece(Y[ix], P[ix]) for ix in idx_list])
    out = dict(point)
    out["auroc_lo"], out["auroc_hi"] = ci(au_b)[1:]
    # ECE is biased upwards in resamples: bias-corrected percentile interval
    # (percentile interval shifted by the bootstrap estimate of bias)
    q_lo, q_hi = ci(ece_b)[1:]
    bias = float(np.nanmean(ece_b)) - point["ece"]
    out["ece_lo"] = max(0.0, q_lo - bias)
    out["ece_hi"] = q_hi - bias
    if P_clean is not None:
        cl_b = np.array([M.macro_auroc(Y[ix], P_clean[ix]) for ix in idx_list])
        d = au_b - cl_b
        out["delta_auroc"] = point["auroc"] - M.macro_auroc(Y, P_clean)
        out["delta_lo"], out["delta_hi"] = ci(d)[1:]
    out["per_class_auroc"] = M.per_class_auroc(Y, P).round(4).tolist()
    return out, au_b


def summarise(ds, preds, Yte, idx_list, n_jobs=6):
    jobs = []
    for (scen, cond), d in preds.items():
        for enc, (P, thr) in d.items():
            Pc = preds.get(("12lead", "clean"), {}).get(enc, (None,))[0]
            if enc == "ecgfounder_1lead":
                Pc = preds[("12lead", "clean")].get("ecgfounder_12lead", (None,))[0]
            jobs.append((scen, cond, enc, P, thr, Pc))
    res = Parallel(n_jobs=n_jobs)(delayed(_summ)(Yte, P, thr, idx_list, Pc)
                                  for _, _, _, P, thr, Pc in jobs)
    rows, boots = [], {}
    for (scen, cond, enc, *_), (r, au_b) in zip(jobs, res):
        rows.append(dict(dataset=ds, scenario=scen, condition=cond, encoder=enc, **r))
        boots[(scen, cond, enc)] = au_b
    return pd.DataFrame(rows), boots


# --------------------------------------------------------------------------- #
# families, rankings
# --------------------------------------------------------------------------- #
def family_members(fam, scen, cond):
    single = len(K.present_leads(cond)) == 1
    if fam == "random_conv":
        return RC_SEEDS
    if fam == "xresnet1d50":
        return XR_SEEDS
    if fam == "ecgfounder":
        return ["ecgfounder_1lead"] if (single and scen == "matched") else ["ecgfounder_12lead"]
    return [fam]


FAMILIES = ["handcrafted", "random_conv", "xresnet1d50", "hubert_small", "ecgfounder", "st_mem"]


def family_scores(df, boots, scen, cond):
    sub = df[(df.scenario == scen) & (df.condition == cond)].set_index("encoder")
    pt, bt, spread = {}, {}, {}
    for f in FAMILIES:
        mem = [m for m in family_members(f, scen, cond) if m in sub.index]
        if not mem or len(mem) < len(family_members(f, scen, cond)):
            continue
        pt[f] = float(sub.loc[mem, "auroc"].mean())
        bt[f] = np.mean([boots[(scen, cond, m)] for m in mem], 0)
        spread[f] = (float(sub.loc[mem, "auroc"].min()), float(sub.loc[mem, "auroc"].max()))
    return pt, bt, spread


def family_table(ds, df, boots):
    """Seed-averaged family AUROC with bootstrap CI, and paired delta vs the
    family's own clean 12-lead score."""
    pc, bc, _ = family_scores(df, boots, "12lead", "clean")
    rows = []
    for scen, cond in sorted({(r.scenario, r.condition) for r in df.itertuples()}):
        pt, bt, spread = family_scores(df, boots, scen, cond)
        for f in pt:
            lo, hi = ci(bt[f])[1:]
            dl, dh = ci(bt[f] - bc[f])[1:] if f in bc else (np.nan, np.nan)
            rows.append(dict(dataset=ds, scenario=scen, condition=cond, family=f,
                             auroc=pt[f], auroc_lo=lo, auroc_hi=hi,
                             delta=pt[f] - pc.get(f, np.nan), delta_lo=dl, delta_hi=dh,
                             seed_min=spread[f][0], seed_max=spread[f][1]))
    return pd.DataFrame(rows)


def rank_table(ds, df, boots):
    pc, bc, _ = family_scores(df, boots, "12lead", "clean")
    clean_rank = sorted(pc, key=lambda f: -pc[f])
    rows = []
    conds = [("12lead", c) for c in K.noise_conditions() if "#r" not in c]
    conds += [(s, c) for s in ("naive", "matched") for c in K.lead_conditions()]
    for scen, cond in conds:
        pt, bt, spread = family_scores(df, boots, scen, cond)
        common = [f for f in clean_rank if f in pt]
        if len(common) < 3:
            continue
        ra = M.rank_agreement({f: pc[f] for f in common}, {f: pt[f] for f in common})
        top_clean = max(common, key=lambda f: pc[f])
        B = len(next(iter(bt.values())))
        mat = np.array([bt[f] for f in common])
        top_b = np.array(common)[np.argmax(mat, 0)]
        rows.append(dict(dataset=ds, scenario=scen, condition=cond, n_families=len(common),
                         kendall_tau=ra["kendall_tau"], inversions=ra["inversions"],
                         clean_top=top_clean, top=max(common, key=lambda f: pt[f]),
                         p_top_changes=float(np.mean(top_b != top_clean)),
                         ranking=" > ".join(sorted(common, key=lambda f: -pt[f])),
                         **{f"auroc_{f}": round(pt[f], 4) for f in common},
                         **{f"seedrange_{f}": f"{spread[f][0]:.3f}-{spread[f][1]:.3f}"
                            for f in ("random_conv", "xresnet1d50") if f in spread}))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# fairness (paired change in subgroup gap)
# --------------------------------------------------------------------------- #
def fairness_table(ds, preds, Yte, meta_te, idx_list):
    sex = meta_te["sex"].to_numpy(dtype=float)
    age = meta_te["age"].to_numpy(dtype=float)
    agegrp = np.where(np.isnan(age), np.nan, (age >= C.AGE_SPLIT).astype(float))
    groups = {"sex": sex, "age": agegrp}
    rows = []
    reps = [e for e in ["handcrafted", "random_conv", "xresnet1d50", "hubert_small",
                        "ecgfounder_12lead", "ecgfounder_1lead", "st_mem"]]
    for scen, cond in [("matched", "leadI"), ("12lead", "em@6dB"), ("12lead", "ma@6dB")]:
        for enc in reps:
            e_clean = "ecgfounder_12lead" if enc == "ecgfounder_1lead" else enc
            if enc not in preds.get((scen, cond), {}) or e_clean not in preds[("12lead", "clean")]:
                continue
            P, _ = preds[(scen, cond)][enc]
            Pc, _ = preds[("12lead", "clean")][e_clean]
            if M.macro_auroc(Yte, P) < C.MIN_AUROC_FOR_FAIRNESS:
                continue
            for gname, g in groups.items():
                gc = M.subgroup_gap(Yte, Pc, g)
                gs = M.subgroup_gap(Yte, P, g)
                d_b = [M.subgroup_gap(Yte[ix], P[ix], g[ix]) - M.subgroup_gap(Yte[ix], Pc[ix], g[ix])
                       for ix in idx_list]
                lo, hi = ci(d_b)[1:]
                d = np.asarray([x for x in d_b if np.isfinite(x)])
                p = min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1))
                rows.append(dict(dataset=ds, scenario=scen, condition=cond, encoder=enc,
                                 attribute=gname, n_missing=int(np.isnan(g).sum()),
                                 gap_clean=gc, gap_shift=gs, delta_gap=gs - gc,
                                 delta_lo=lo, delta_hi=hi, p_boot=p))
    df = pd.DataFrame(rows)
    if len(df):                                   # Holm correction across all comparisons
        order = np.argsort(df.p_boot.to_numpy())
        m, adj, run = len(df), np.empty(len(df)), 0.0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (m - rank) * df.p_boot.iloc[i]))
            adj[i] = run
        df["p_holm"] = adj
        df["significant"] = df.p_holm < 0.05
    return df


# --------------------------------------------------------------------------- #
# Real device: CinC 2017 (AliveCor), AF vs normal
# --------------------------------------------------------------------------- #
def cinc_table(probes_chapman, B):
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    _, Yc, meta = D.load_cinc2017()
    lab = meta["label"].to_numpy()
    an = np.isin(lab, ["A", "N"])
    y = (lab[an] == "A").astype(int)
    af = C.CHAPMAN_CLASSES.index("AFIB")
    rng = np.random.default_rng(C.SEED)
    idx_list = [rng.integers(0, an.sum(), an.sum()) for _ in range(B)]
    rows, curves = [], {}
    for enc in ALL_ENC:
        if not X.exists("cinc", "test", "leadI", enc):
            continue
        E = X.load("cinc", "test", "leadI", enc)
        for scen, cfg in (("naive", "12lead"), ("matched", "leadI")):
            pr = probes_chapman.get((enc, cfg))
            if pr is None:
                continue
            p_all = pr.predict_proba(E)[:, af]
            p, thr = p_all[an], pr.thresholds[af]
            au_b = [M.auroc(y[ix], p[ix]) for ix in idx_list]
            op = M.operating_point(y, p, thr)
            rows.append(dict(encoder=enc, scenario=f"chapman->{scen}", auroc=M.auroc(y, p),
                             auroc_lo=ci(au_b)[1], auroc_hi=ci(au_b)[2], ece=M.ece(y, p),
                             threshold=thr, **op,
                             flag_rate_noisy=float(np.mean(p_all[lab == "~"] >= thr)),
                             flag_rate_other=float(np.mean(p_all[lab == "O"] >= thr))))
            curves[(enc, scen)] = M.reliability_curve(y, p)
        # in-domain ceiling: 5-fold CV on the device data itself
        oof = np.zeros(an.sum())
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=C.SEED).split(E[an], y):
            mdl = make_pipeline(StandardScaler(), LogisticRegressionCV(
                Cs=C.PROBE_C_GRID, cv=3, scoring="roc_auc", max_iter=3000))
            mdl.fit(E[an][tr], y[tr])
            oof[te] = mdl.predict_proba(E[an][te])[:, 1]
        au_b = [M.auroc(y[ix], oof[ix]) for ix in idx_list]
        rows.append(dict(encoder=enc, scenario="in-device 5-fold CV", auroc=M.auroc(y, oof),
                         auroc_lo=ci(au_b)[1], auroc_hi=ci(au_b)[2], ece=M.ece(y, oof)))
    meta_out = dict(n_af=int(y.sum()), n_normal=int((1 - y).sum()),
                    n_noisy=int((lab == "~").sum()), n_other=int((lab == "O").sum()))
    return pd.DataFrame(rows), curves, meta_out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=C.BOOTSTRAP_B)
    ap.add_argument("--datasets", nargs="+", default=["ptbxl", "chapman"])
    a = ap.parse_args()
    T = C.TABLES_DIR
    sp = C.RESULTS_DIR / "summary_v2.json"           # merge across separate runs
    summary = json.loads(sp.read_text()) if sp.exists() else {}
    probes_by_ds = {}
    for ds in a.datasets:
        t0 = time.time()
        sd = split_data(ds)
        Yte, meta_te = sd["test"]
        idx_list = grouped_indices(meta_te["patient_id"].to_numpy(), B=a.B)
        preds, probes = predictions(ds, sd)
        probes_by_ds[ds] = probes
        print(f"[{ds}] predictions ready ({time.time() - t0:.0f}s); bootstrapping...", flush=True)
        df, boots = summarise(ds, preds, Yte, idx_list)
        df["probe_C"] = [getattr(probes.get((r.encoder, "12lead" if r.scenario != "matched"
                                             else r.condition.split("+")[0])), "C", np.nan)
                         for r in df.itertuples()]
        df.to_csv(T / f"all_conditions_{ds}.csv", index=False)
        family_table(ds, df, boots).to_csv(T / f"families_{ds}.csv", index=False)
        rk = rank_table(ds, df, boots)
        rk.to_csv(T / f"rank_stability_{ds}.csv", index=False)
        fr = fairness_table(ds, preds, Yte, meta_te, idx_list)
        fr.to_csv(T / f"fairness_{ds}.csv", index=False)
        with open(C.PREDICTIONS_DIR / f"{ds}.pkl", "wb") as f:
            pickle.dump(dict(preds=preds, Yte=Yte, meta_te=meta_te,
                             classes=D.CLASSES[ds],
                             probe_val={f"{k[0]}|{k[1]}": (v.val_auroc, v.C)
                                        for k, v in probes.items()}), f)
        summary[ds] = dict(n_test=int(len(Yte)), n_train_probe=int(len(sd["train"][0])),
                           n_val=int(len(sd["val"][0])),
                           prevalence=dict(zip(D.CLASSES[ds], Yte.mean(0).round(4).tolist())))
        print(f"[{ds}] done in {time.time() - t0:.0f}s", flush=True)
    if "chapman" in probes_by_ds:
        ct, curves, cm = cinc_table(probes_by_ds["chapman"], a.B)
        ct.to_csv(T / "cinc2017_af.csv", index=False)
        with open(C.PREDICTIONS_DIR / "cinc_curves.pkl", "wb") as f:
            pickle.dump(curves, f)
        summary["cinc2017"] = cm
    (C.RESULTS_DIR / "summary_v2.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
