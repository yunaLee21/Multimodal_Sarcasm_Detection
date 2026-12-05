"""P14 representation analysis: one-vs-rest linear probes on frozen pre-head features z (LA stage 1 vs CE stage 1),
plus ranking quality (average precision) of every arm's own class scores.

    VIMMSD_ENV=server python scripts/analysis/p14/probe.py
    VIMMSD_ENV=server python scripts/analysis/p14/probe.py --out-root data/server/outputs/p14_ce_crt_smoke --folds 0 --reps E=F_f{f}_smoke --arms --n-boot 50

Features: <out-root>/<crt run>/features.pt saved by crt.py --save-features (z of the fold's training portion and of
the held-out fold, from the eval-mode forward path of the exact stage-1 checkpoint; B_f* holds A's z, F_f* holds E's z).
Probe (identical for both representations, fixed before any result): StandardScaler fitted on the training portion,
LogisticRegression(L2, C=1.0, lbfgs, max_iter=5000, no class weight), binary target y == c for c in {text, image}.
Fitted on the fold's training portion only, scored on the held-out fold. Metrics: AP and ROC-AUC per fold and on the
pooled out-of-fold scores (pooled AP mixes three separately fitted probes; per-fold values are reported too).
Arm scores: prob_<class> columns of each arm's oof_predictions.csv (A, B, E, F) -> AP / AUC, threshold-free, so they
separate ranking (discrimination) from prediction frequency.
Paired differences use the same grouped bootstrap as analyze.py (fold-manifest duplicate groups, B = --n-boot,
seed 20261210)."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler

LABELS = ["not-sarcasm", "text-sarcasm", "image-sarcasm", "multi-sarcasm"]
TARGETS = {"text": 1, "image": 2}
PROBE = dict(C=1.0, max_iter=5000, solver="lbfgs")


def load_feats(path, split):
    d = torch.load(path, map_location="cpu", weights_only=False)[split]
    return list(d["ids"]), d["labels"].numpy(), d["z"].float().numpy()


def fit_probe(z_tr, y_tr, z_ev):
    sc = StandardScaler().fit(z_tr.astype(np.float64))
    clf = LogisticRegression(**PROBE).fit(sc.transform(z_tr.astype(np.float64)), y_tr)
    return clf.predict_proba(sc.transform(z_ev.astype(np.float64)))[:, 1], int(clf.n_iter_[0])


def grouped_boot(y_bin, scores, groups, n_boot, seed, pairs):
    """scores: {name: (N,)}. Returns point AP, CI for each series and for each (a, b) difference a - b."""
    units, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    names = list(scores)
    boot = {n: np.empty(n_boot) for n in names}
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, len(units), len(units)), minlength=len(units))[inv].astype(float)
        if (w * y_bin).sum() == 0:
            for n in names:
                boot[n][b] = np.nan
            continue
        for n in names:
            boot[n][b] = average_precision_score(y_bin, scores[n], sample_weight=w)
    out = {}
    for n in names:
        lo, hi = np.nanpercentile(boot[n], [2.5, 97.5])
        out[n] = {"ap": float(average_precision_score(y_bin, scores[n])), "ci95": [float(lo), float(hi)]}
    for a, b in pairs:
        if a in scores and b in scores:
            d = boot[a] - boot[b]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            out[f"{a} - {b}"] = {"diff": out[a]["ap"] - out[b]["ap"], "ci95": [float(lo), float(hi)],
                                 "share_le_0": float(np.nanmean(d <= 0))}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", default="data/server/outputs/p14_ce_crt")
    p.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2])
    p.add_argument("--reps", nargs="*", default=["LA=B_f{f}_s42", "CE=F_f{f}_s42"],
                   help="representation=crt run dir pattern holding features.pt")
    p.add_argument("--arms", nargs="*", default=["A=A_f{f}_s42", "B=B_f{f}_s42", "E=E_f{f}_s42", "F=F_f{f}_s42"],
                   help="arm=run dir pattern holding oof_predictions.csv (empty list: skip)")
    p.add_argument("--n-boot", type=int, default=10000)
    args = p.parse_args()
    root = Path(args.out_root)
    dest = root / "analysis_probe"
    dest.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path("data/processed/empirical/splits/folds_k3_s42.json").read_text())
    reps = dict(r.split("=", 1) for r in args.reps)
    arms = dict(a.split("=", 1) for a in args.arms)

    per_fold, oof = [], {}
    ids_ref = None
    for f in args.folds:
        fold_ids = None
        for rep, pat in reps.items():
            path = root / pat.format(f=f) / "features.pt"
            ids_tr, y_tr, z_tr = load_feats(path, "train")
            ids_ev, y_ev, z_ev = load_feats(path, "oof")
            assert not set(ids_tr) & set(ids_ev)
            assert all(manifest["folds"][i] == f for i in ids_ev)
            if fold_ids is None:
                fold_ids = ids_ev
            assert ids_ev == fold_ids, "representations must be scored on identical ids in identical order"
            for cname, c in TARGETS.items():
                s, it = fit_probe(z_tr, (y_tr == c).astype(int), z_ev)
                yb = (y_ev == c).astype(int)
                per_fold.append({"fold": f, "rep": rep, "target": cname, "n_train_pos": int((y_tr == c).sum()),
                                 "n_eval_pos": int(yb.sum()), "prevalence": float(yb.mean()),
                                 "ap": float(average_precision_score(yb, s)), "auc": float(roc_auc_score(yb, s)),
                                 "lbfgs_iter": it})
                oof.setdefault((f"probe_{rep}", cname), []).append(pd.Series(s, index=ids_ev))
            oof.setdefault(("label", None), []).append(pd.Series(y_ev, index=ids_ev)) if rep == list(reps)[0] else None
        for arm, pat in arms.items():
            df = pd.read_csv(root / pat.format(f=f) / "oof_predictions.csv", dtype={"id": str}).set_index("id")
            for cname, c in TARGETS.items():
                oof.setdefault((f"arm_{arm}", cname), []).append(df.loc[fold_ids, f"prob_{LABELS[c]}"])
                yb = (df.loc[fold_ids, "label"] == LABELS[c]).astype(int).to_numpy()
                per_fold.append({"fold": f, "rep": f"arm_{arm}", "target": cname, "n_eval_pos": int(yb.sum()),
                                 "prevalence": float(yb.mean()),
                                 "ap": float(average_precision_score(yb, df.loc[fold_ids, f"prob_{LABELS[c]}"])),
                                 "auc": float(roc_auc_score(yb, df.loc[fold_ids, f"prob_{LABELS[c]}"]))})
    y_all = pd.concat(oof[("label", None)])
    ids = list(y_all.index)
    groups = np.array([manifest["groups"][i] for i in ids])
    result = {"probe": {"scaler": "StandardScaler (train portion)", "model": "LogisticRegression", **PROBE,
                        "penalty": "l2", "class_weight": None},
              "bootstrap": {"B": args.n_boot, "unit": "fold-manifest duplicate group", "seed": 20261210},
              "per_fold": per_fold, "pooled": {}}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (cname, c) in zip(axes, TARGETS.items()):
        yb = (y_all.to_numpy() == c).astype(int)
        series = {k[0]: pd.concat(v).loc[ids].to_numpy() for k, v in oof.items() if k[1] == cname}
        pairs = [("probe_CE", "probe_LA"), ("arm_E", "arm_A"), ("arm_B", "arm_A"), ("arm_F", "arm_E"),
                 ("arm_F", "arm_B"), ("arm_F", "arm_A"), ("probe_LA", "arm_A"), ("probe_CE", "arm_E")]
        res = grouped_boot(yb, series, groups, args.n_boot, 20261210 + c, pairs)
        for n, sc in series.items():
            res[n]["auc"] = float(roc_auc_score(yb, sc))
        res["prevalence"] = float(yb.mean())
        res["n_pos"] = int(yb.sum())
        result["pooled"][cname] = res
        for n, sc in series.items():
            pr, rc, _ = precision_recall_curve(yb, sc)
            ax.plot(rc, pr, label=f"{n} AP={res[n]['ap']:.3f}", lw=1.2, ls="-" if n.startswith("probe") else "--")
        ax.axhline(yb.mean(), color="grey", lw=0.8, ls=":")
        ax.set_title(f"pooled OOF PR: {cname} (n_pos={yb.sum()}, prevalence {yb.mean():.3f})")
        ax.set_xlabel("recall"), ax.set_ylabel("precision"), ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(dest / "pr_curves.png", dpi=130)
    pd.DataFrame(per_fold).to_csv(dest / "per_fold.csv", index=False)
    pd.DataFrame({"id": ids, "label": y_all.to_numpy(),
                  **{f"{k[0]}_{k[1]}": pd.concat(v).loc[ids].to_numpy() for k, v in oof.items() if k[1]}}).to_csv(
        dest / "oof_scores.csv", index=False)
    (dest / "results.json").write_text(json.dumps(result, indent=2))
    print(pd.DataFrame(per_fold).to_string())
    print(json.dumps(result["pooled"], indent=1))


if __name__ == "__main__":
    main()
