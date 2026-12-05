"""P14 analysis: pooled out-of-fold (stage `folds`) or official private test (stage `final`).
Adapted from scripts/analysis/p13/analyze.py (same metric code and bootstrap), with arms A/B/E/F, the P14 contrasts,
intervals for macro-F1 AND for text / image F1 differences, and loss curves.

    VIMMSD_ENV=server python scripts/analysis/p14/analyze.py folds
    VIMMSD_ENV=server python scripts/analysis/p14/analyze.py final --arms 'A=data/server/outputs/p14_ce_crt/final_A_s{seed}' \
        'F=data/server/outputs/p14_ce_crt/final_F_s{seed}'

Writes into <out-root>/analysis_<stage>/. Bootstrap: B = 10,000 replicates; resampling unit = caption/image duplicate
group (union-find over normalised caption or image MD5; fold manifest for OOF, rebuilt with the same function for the
private test), plus an ID-level bootstrap for reference. RNG: numpy default_rng, seeds 20261204 (OOF group),
20261205 (OOF id), 20261206 (private group), 20261207 (private id). Each replicate draws units with replacement; an
example's weight = number of times its unit was drawn; metrics are computed from the weighted confusion matrix. Seeds
are never independent observations: on the private test each replicate averages the metric over seeds.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["not-sarcasm", "text-sarcasm", "image-sarcasm", "multi-sarcasm"]
SHORT = ["not", "text", "image", "multi"]
K = 4
B = 10000
CONTRASTS = [("E-A", {"E": 1, "A": -1}), ("B-A", {"B": 1, "A": -1}), ("F-E", {"F": 1, "E": -1}),
             ("F-B", {"F": 1, "B": -1}), ("F-A", {"F": 1, "A": -1}),
             ("(F-E)-(B-A)", {"F": 1, "E": -1, "B": -1, "A": 1})]
METRICS = ("macro_f1", "text_f1", "image_f1")


def macro_f1_from_cm(cm):
    """cm[..., true, pred] -> (..., ) macro-F1, and per-class f1 (..., K)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    pred = cm.sum(-2)
    true = cm.sum(-1)
    denom = pred + true
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
    return f1.mean(-1), f1


def metric_vec(cm):
    mf1, f1 = macro_f1_from_cm(cm)
    return np.array([mf1, f1[1], f1[2]])


def confusion(y, p, w=None):
    return np.bincount(y * K + p, weights=w, minlength=K * K).reshape(K, K)


def describe(y, p, prob_text=None):
    cm = confusion(y, p)
    mf1, f1 = macro_f1_from_cm(cm.astype(float))
    d = {"n": int(len(y)), "macro_f1_4": float(mf1), "macro_f1_3": float(np.mean([f1[0], f1[2], f1[3]])),
         "accuracy": float(np.trace(cm) / cm.sum()), "confusion_matrix": cm.astype(int).tolist(),
         "predicted_counts": dict(zip(SHORT, cm.sum(0).astype(int).tolist())),
         "true_counts": dict(zip(SHORT, cm.sum(1).astype(int).tolist()))}
    for c, s in enumerate(SHORT):
        tp, fp, fn = int(cm[c, c]), int(cm[:, c].sum() - cm[c, c]), int(cm[c, :].sum() - cm[c, c])
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        d[s] = {"precision": prec, "recall": rec, "f1": float(f1[c]), "support": int(cm[c].sum()),
                "predicted": int(cm[:, c].sum()), "tp": tp, "fp": fp, "fn": fn}
    for c, s in ((1, "text"), (2, "image")):
        d[f"{s}_fp_by_true_class"] = {t: int(cm[j, c]) for j, t in enumerate(SHORT) if j != c}
    if prob_text is not None:
        d["mean_prob_text"] = float(np.mean(prob_text))
    return d


def load_preds(path):
    return pd.read_csv(path, dtype={"id": str}).set_index("id")


def encode(df, ids):
    y = df.loc[ids, "label"].map(LABELS.index).to_numpy()
    p = df.loc[ids, "pred"].map(LABELS.index).to_numpy()
    return y, p, df.loc[ids, "prob_text-sarcasm"].to_numpy()


def bootstrap(y, preds_by_arm, unit_index, rng, n_boot=B):
    """preds_by_arm: {arm: (S, N)} predictions for S seeds. Returns {metric: {contrast: {...}}}."""
    units, inv = np.unique(unit_index, return_inverse=True)
    members_count = np.bincount(inv, minlength=len(units))
    arms = list(preds_by_arm)
    codes = {a: y[None, :] * K + preds_by_arm[a] for a in arms}
    point = {a: np.mean([metric_vec(confusion(y, s).astype(float)) for s in preds_by_arm[a]], axis=0) for a in arms}
    boot = {a: np.empty((n_boot, len(METRICS))) for a in arms}
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, len(units), len(units)), minlength=len(units))[inv].astype(float)
        for a in arms:
            boot[a][b] = np.mean([metric_vec(np.bincount(c, weights=w, minlength=K * K).reshape(K, K))
                                  for c in codes[a]], axis=0)
    out = {m: {} for m in METRICS}
    for name, coef in CONTRASTS:
        if not all(a in arms for a in coef):
            continue
        pt = sum(v * point[a] for a, v in coef.items())
        dist = sum(v * boot[a] for a, v in coef.items())
        for j, m in enumerate(METRICS):
            lo, hi = np.percentile(dist[:, j], [2.5, 97.5])
            out[m][name] = {"point": float(pt[j]), "ci95": [float(lo), float(hi)],
                            "share_le_0": float(np.mean(dist[:, j] <= 0))}
    for a in arms:
        for j, m in enumerate(METRICS):
            lo, hi = np.percentile(boot[a][:, j], [2.5, 97.5])
            out[m][a] = {"point": float(point[a][j]), "ci95": [float(lo), float(hi)]}
    return out, {"n_units": int(len(units)), "n_multi_member_units": int((members_count > 1).sum())}


def flips(y, p_from, p_to):
    rows = []
    for c, s in enumerate(SHORT):
        m = y == c
        rows.append({"true": s, "n": int(m.sum()), "fixed": int(((p_from != c) & (p_to == c) & m).sum()),
                     "broken": int(((p_from == c) & (p_to != c) & m).sum())})
    return rows


def stage1_info(run):
    hist = json.loads((run / "history.json").read_text())
    cfg = json.loads((run / "config.json").read_text())
    exposure = json.loads((run / "exposure.json").read_text()) if (run / "exposure.json").exists() else None
    return {"epochs_run": len(hist), "epochs_budget": cfg["train"]["epochs"],
            "checkpoint_selection": cfg["train"].get("checkpoint_selection", "best"),
            "final_epoch_kept": len(hist) == cfg["train"]["epochs"] and cfg["train"].get("checkpoint_selection") == "last",
            "train_loss": [h["train_loss"] for h in hist], "public_test_macro_f1_monitor": [h["val_macro_f1"] for h in hist],
            "loss": cfg["loss"]["name"], "commit": cfg.get("commit"), "exposure": exposure}


def crt_info(run):
    cm = json.loads((run / "crt_meta.json").read_text())
    c = cm["checks"]
    ok = (c["frozen_params_unchanged"] and all(c["head_params_moved"].values()) and not c["non_head_params_with_grad"]
          and not c.get("frozen_modules_in_train_mode") and all(v == 0.0 for k, v in c.items() if "max_abs_logit_diff" in k))
    return {"stage1": cm["stage1"]["run_dir"], "stage1_sha256": cm["stage1"]["sha256"],
            "stage1_checkpoint_is_final_epoch": cm["stage1"].get("checkpoint_is_final_epoch"), "commit": cm["commit"],
            "determinism": cm["determinism"], "sampling": cm["sampling"], "checks_ok": bool(ok),
            "loss_per_pass": cm.get("loss_per_pass"), "max_logit_diff": max(v for k, v in c.items() if "max_abs_logit_diff" in k)}


def plot_losses(run_info, dest, folds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for f in folds:
        for arm, ls in (("A", "-"), ("E", "--")):
            i = run_info.get(f"{arm}_f{f}")
            if i:
                axes[0].plot(range(1, len(i["train_loss"]) + 1), i["train_loss"], ls, label=f"{arm} f{f}")
        for arm, ls in (("B", "-"), ("F", "--")):
            i = run_info.get(f"{arm}_f{f}")
            if i and i.get("loss_per_pass"):
                axes[1].plot(range(1, len(i["loss_per_pass"]) + 1), i["loss_per_pass"], ls, marker="o", label=f"{arm} f{f}")
    axes[0].set(title="stage 1 train loss per epoch (A: LA loss, E: CE)", xlabel="epoch", ylabel="loss")
    axes[1].set(title="cRT train CE per pass (class-balanced draws)", xlabel="pass (= ceil(n_train/16) steps)", ylabel="loss")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(dest / "loss_curves.png", dpi=130)


def run_folds(args):
    out = Path(args.out_root)
    dest = out / "analysis_folds"
    dest.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path("data/processed/empirical/splits/folds_k3_s42.json").read_text())
    dirs = dict(a.split("=", 1) for a in args.arms) if args.arms else \
        {"A": "A_f{f}_s42", "B": "B_f{f}_s42", "E": "E_f{f}_s42", "F": "F_f{f}_s42"}
    frames, per_fold, run_info = {}, [], {}
    for arm, pat in dirs.items():
        parts = []
        for f in args.folds:
            run = out / pat.format(f=f)
            df = load_preds(run / "oof_predictions.csv")
            assert all(manifest["folds"][i] == f for i in df.index), f"{run}: ids outside fold {f}"
            y, p, pt = encode(df, df.index)
            m = describe(y, p, pt)
            per_fold.append({"arm": arm, "fold": f, "n": m["n"], "macro_f1_4": m["macro_f1_4"], "accuracy": m["accuracy"],
                             **{f"{c}_{k}": m[c][k] for c in ("text", "image") for k in ("precision", "recall", "f1", "tp", "fp", "fn", "predicted")},
                             "not_f1": m["not"]["f1"], "multi_f1": m["multi"]["f1"]})
            parts.append(df)
            run_info[f"{arm}_f{f}"] = crt_info(run) if (run / "crt_meta.json").exists() else stage1_info(run)
        frames[arm] = pd.concat(parts)
    ids = sorted(frames[next(iter(frames))].index)
    if args.folds == [0, 1, 2]:
        assert len(ids) == 10805
    assert all(sorted(fr.index) == ids for fr in frames.values()), "OOF id sets differ"
    y = encode(frames[next(iter(frames))], ids)[0]
    for a in frames:
        assert (encode(frames[a], ids)[0] == y).all()
    pooled = {a: describe(*encode(frames[a], ids)) for a in frames}
    preds = {a: encode(frames[a], ids)[1][None, :] for a in frames}

    det, prov = {}, {}
    for f in args.folds:
        if f"B_f{f}" in run_info and f"F_f{f}" in run_info:
            b, d = run_info[f"B_f{f}"]["determinism"], run_info[f"F_f{f}"]["determinism"]
            det[f] = {k: b[k] == d[k] for k in b}
        for crt, base in (("B", "A"), ("F", "E")):
            if f"{crt}_f{f}" in run_info and base in dirs:
                ck = out / dirs[base].format(f=f) / "best.pt"
                prov[f"{crt}_f{f}"] = run_info[f"{crt}_f{f}"]["stage1_sha256"] == hashlib.sha256(ck.read_bytes()).hexdigest()

    gid = np.array([manifest["groups"][i] for i in ids])
    group_ci, gmeta = bootstrap(y, preds, gid, np.random.default_rng(20261204), args.n_boot)
    id_ci, _ = bootstrap(y, preds, np.arange(len(ids)), np.random.default_rng(20261205), args.n_boot)
    flip = {f"{a}->{b}": flips(y, preds[a][0], preds[b][0]) for a, b in
            (("A", "E"), ("A", "B"), ("E", "F"), ("B", "F"), ("A", "F")) if a in preds and b in preds}
    result = {"pooled": pooled, "per_fold": per_fold, "runs": run_info, "bf_determinism_equal": det,
              "crt_uses_exact_stage1_checkpoint": prov, "contrasts_group_bootstrap": group_ci,
              "contrasts_id_bootstrap": id_ci,
              "bootstrap": {"B": args.n_boot, **gmeta, "unit": "fold-manifest duplicate group",
                            "seeds": {"group": 20261204, "id": 20261205}},
              "flips_by_true_class": flip}
    (dest / "results.json").write_text(json.dumps(result, indent=2))
    pd.DataFrame(per_fold).to_csv(dest / "per_fold.csv", index=False)
    merged = pd.DataFrame({"id": ids, "fold": [manifest["folds"][i] for i in ids], "group": gid,
                           "label": frames[next(iter(frames))].loc[ids, "label"].to_numpy()})
    for a in frames:
        merged[f"pred_{a}"] = frames[a].loc[ids, "pred"].to_numpy()
        for c in ("text-sarcasm", "image-sarcasm"):
            merged[f"prob_{c.split('-')[0]}_{a}"] = frames[a].loc[ids, f"prob_{c}"].to_numpy()
    merged.to_csv(dest / "oof_predictions_all_arms.csv", index=False)
    plot_losses(run_info, dest, args.folds)
    print(pd.DataFrame(per_fold).to_string())
    for a, m in pooled.items():
        t, i = m["text"], m["image"]
        print(f"{a}: macroF1 {m['macro_f1_4']:.4f} | acc {m['accuracy']:.4f} | text P {t['precision']:.3f} R {t['recall']:.3f} "
              f"F1 {t['f1']:.3f} TP {t['tp']} FP {t['fp']} pred {t['predicted']} | image P {i['precision']:.3f} "
              f"R {i['recall']:.3f} F1 {i['f1']:.3f} pred {i['predicted']} | {m['predicted_counts']}")
    print(json.dumps(group_ci, indent=1))
    print("B/F determinism", det, "| exact ckpt", prov, "| checks", {k: v.get("checks_ok") for k, v in run_info.items() if "checks_ok" in v})


def test_groups(ids):
    from vimmsd.data.splits import build_groups

    raw = Path("data/server/raw")
    js = json.loads((raw / "vimmsd-private-test.json").read_text(encoding="utf-8"))
    img = raw / "private-test-images" / "test-images"
    caps = {i: js[i].get("caption") or "" for i in ids}
    md5 = {}
    for i in ids:
        p = img / js[i]["image"]
        md5[i] = hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else f"missing:{i}"
    g = build_groups(caps, md5)
    return np.array([g[i] for i in ids])


def run_final(args):
    dest = Path(args.out_root) / "analysis_final"
    dest.mkdir(parents=True, exist_ok=True)
    seeds = [42, 1, 2]
    arm_dirs = dict(a.split("=", 1) for a in args.arms)
    frames = {a: {s: load_preds(Path(pat.format(seed=s)) / "test_predictions.csv") for s in seeds} for a, pat in arm_dirs.items()}
    first = next(iter(frames))
    ids = sorted(frames[first][42].index)
    assert len(ids) == 1504
    y = encode(frames[first][42], ids)[0]
    per_seed, preds = [], {}
    for a in frames:
        preds[a] = []
        for s in seeds:
            yy, p, pt = encode(frames[a][s], ids)
            assert (yy == y).all()
            preds[a].append(p)
            m = describe(yy, p, pt)
            per_seed.append({"arm": a, "seed": s, "macro_f1_4": m["macro_f1_4"], "macro_f1_3": m["macro_f1_3"],
                             "accuracy": m["accuracy"], **{f"{c}_{k}": m[c][k] for c in SHORT for k in ("precision", "recall", "f1")},
                             **{f"{c}_{k}": m[c][k] for c in ("text", "image") for k in ("tp", "fp", "fn", "predicted")},
                             "confusion_matrix": m["confusion_matrix"], "predicted_counts": m["predicted_counts"]})
        preds[a] = np.stack(preds[a])
    gid = test_groups(ids)
    group_ci, gmeta = bootstrap(y, preds, gid, np.random.default_rng(20261206), args.n_boot)
    id_ci, _ = bootstrap(y, preds, np.arange(len(ids)), np.random.default_rng(20261207), args.n_boot)
    per_seed_diff = {}
    for name, coef in CONTRASTS:
        if all(a in preds for a in coef):
            per_seed_diff[name] = [sum(v * next(r["macro_f1_4"] for r in per_seed if r["arm"] == a and r["seed"] == s)
                                       for a, v in coef.items()) for s in seeds]
    result = {"arms": arm_dirs, "per_seed": per_seed, "per_seed_contrasts_macro_f1": per_seed_diff,
              "contrasts_group_bootstrap": group_ci, "contrasts_id_bootstrap": id_ci,
              "bootstrap": {"B": args.n_boot, **gmeta, "unit": "private-test duplicate group (caption or image md5)",
                            "seeds": "averaged inside each replicate", "rng": {"group": 20261206, "id": 20261207}}}
    (dest / "results.json").write_text(json.dumps(result, indent=2))
    pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in per_seed]).to_csv(
        dest / "per_seed.csv", index=False)
    print(json.dumps({k: result[k] for k in ("per_seed_contrasts_macro_f1", "contrasts_group_bootstrap")}, indent=1))
    print(pd.read_csv(dest / "per_seed.csv")[["arm", "seed", "macro_f1_4", "accuracy", "text_precision", "text_recall",
                                              "text_f1", "text_tp", "text_fp", "text_predicted", "image_f1"]].to_string())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["folds", "final"])
    p.add_argument("--arms", nargs="*", default=[])
    p.add_argument("--out-root", default="data/server/outputs/p14_ce_crt")
    p.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2])
    p.add_argument("--n-boot", type=int, default=B)
    args = p.parse_args()
    (run_folds if args.stage == "folds" else run_final)(args)


if __name__ == "__main__":
    main()
