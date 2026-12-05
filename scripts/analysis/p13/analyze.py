"""P13 analysis: pooled out-of-fold (stage `folds`) or official private test (stage `final`).

    VIMMSD_ENV=server python scripts/analysis/p13/analyze.py folds
    VIMMSD_ENV=server python scripts/analysis/p13/analyze.py final --arms A=data/server/outputs/p12_srw/final_tau100_s{seed} \
        D=data/server/outputs/p13_la_cw_crt/final_D_s{seed}

Writes into data/server/outputs/p13_la_cw_crt/analysis_<stage>/. Group bootstrap units: the caption/image-duplicate
groups (union-find over normalised caption or image MD5; for OOF read from the fold manifest, for the private test
rebuilt with the same function). Seeds are never treated as independent observations: each replicate resamples
examples (groups) once and averages the metric over seeds inside the replicate.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("data/server/outputs/p13_la_cw_crt")
LABELS = ["not-sarcasm", "text-sarcasm", "image-sarcasm", "multi-sarcasm"]
SHORT = ["not", "text", "image", "multi"]
K = 4
B = 10000
CONTRASTS = [("B-A", {"B": 1, "A": -1}), ("C-A", {"C": 1, "A": -1}), ("D-C", {"D": 1, "C": -1}),
             ("D-B", {"D": 1, "B": -1}), ("D-A", {"D": 1, "A": -1}),
             ("(D-C)-(B-A)", {"D": 1, "C": -1, "B": -1, "A": 1})]


def macro_f1_from_cm(cm):
    """cm[..., true, pred] -> (..., ) macro-F1, and per-class f1 (..., K)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    pred = cm.sum(-2)
    true = cm.sum(-1)
    denom = pred + true
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
    return f1.mean(-1), f1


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
    d["text_fp_by_true_class"] = dict(zip(SHORT, cm[:, 1].astype(int).tolist()))
    d["text_fp_by_true_class"]["text"] = 0
    if prob_text is not None:
        d["mean_prob_text"] = float(np.mean(prob_text))
        d["mean_prob_text_on_text"] = float(np.mean(prob_text[y == 1])) if (y == 1).any() else None
        d["mean_prob_text_on_nontext"] = float(np.mean(prob_text[y != 1]))
    return d


def load_preds(path):
    df = pd.read_csv(path, dtype={"id": str}).set_index("id")
    return df


def encode(df, ids):
    y = df.loc[ids, "label"].map(LABELS.index).to_numpy()
    p = df.loc[ids, "pred"].map(LABELS.index).to_numpy()
    return y, p, df.loc[ids, "prob_text-sarcasm"].to_numpy()


def bootstrap(y, preds_by_arm, unit_index, rng, n_boot=B):
    """preds_by_arm: {arm: array (S, N)} predictions for S seeds. unit_index: array (N,) of resampling units.
    Returns {contrast: (point, lo, hi, share<=0)} and per-arm bootstrap means of macro-F1."""
    units, inv = np.unique(unit_index, return_inverse=True)
    members_count = np.bincount(inv, minlength=len(units))
    arms = list(preds_by_arm)
    codes = {a: y[None, :] * K + preds_by_arm[a] for a in arms}
    point = {a: np.mean([macro_f1_from_cm(confusion(y, s).astype(float))[0] for s in preds_by_arm[a]]) for a in arms}
    boot = {a: np.empty(n_boot) for a in arms}
    for b in range(n_boot):
        draw = np.bincount(rng.integers(0, len(units), len(units)), minlength=len(units))
        w = draw[inv].astype(float)  # weight of each example = times its unit was drawn
        for a in arms:
            vals = [macro_f1_from_cm(np.bincount(c, weights=w, minlength=K * K).reshape(K, K))[0] for c in codes[a]]
            boot[a][b] = np.mean(vals)
    out = {}
    for name, coef in CONTRASTS:
        if not all(a in arms for a in coef):
            continue
        pt = sum(v * point[a] for a, v in coef.items())
        dist = sum(v * boot[a] for a, v in coef.items())
        lo, hi = np.percentile(dist, [2.5, 97.5])
        out[name] = {"point": float(pt), "ci95": [float(lo), float(hi)], "share_le_0": float(np.mean(dist <= 0))}
    return out, {"n_units": int(len(units)), "n_multi_member_units": int((members_count > 1).sum())}


def flips(y, p_from, p_to):
    rows = []
    for c, s in enumerate(SHORT):
        m = y == c
        rows.append({"true": s, "n": int(m.sum()), "fixed": int(((p_from != c) & (p_to == c) & m).sum()),
                     "broken": int(((p_from == c) & (p_to != c) & m).sum())})
    return rows


def run_folds(args):
    dest = OUT / "analysis_folds"
    dest.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path("data/processed/empirical/splits/folds_k3_s42.json").read_text())
    dirs = {"A": "A_f{f}_s42", "B": "B_f{f}_s42", "C": "C_f{f}_s42", "D": "D_f{f}_s42"}
    frames, per_fold, run_info = {}, [], {}
    for arm, pat in dirs.items():
        parts = []
        for f in range(3):
            run = OUT / pat.format(f=f)
            df = load_preds(run / "oof_predictions.csv")
            assert all(manifest["folds"][i] == f for i in df.index), f"{run}: ids outside fold {f}"
            y, p, pt = encode(df, df.index)
            m = describe(y, p, pt)
            per_fold.append({"arm": arm, "fold": f, "n": m["n"], "macro_f1_4": m["macro_f1_4"],
                             "text_p": m["text"]["precision"], "text_r": m["text"]["recall"], "text_f1": m["text"]["f1"],
                             "text_tp": m["text"]["tp"], "text_fp": m["text"]["fp"], "text_pred": m["text"]["predicted"],
                             "image_f1": m["image"]["f1"], "not_f1": m["not"]["f1"], "multi_f1": m["multi"]["f1"]})
            parts.append(df)
            info = {}
            if (run / "best_val_metrics.json").exists():
                hist = json.loads((run / "history.json").read_text())
                best = max(range(len(hist)), key=lambda e: (hist[e]["val_select"], -e))
                info = {"selected_epoch": hist[best]["epoch"] + 1, "epochs_run": len(hist),
                        "public_test_select_score": hist[best]["val_select"],
                        "commit": json.loads((run / "config.json").read_text()).get("commit")}
            if (run / "crt_meta.json").exists():
                cm = json.loads((run / "crt_meta.json").read_text())
                info = {"stage1": cm["stage1"]["run_dir"], "stage1_sha256": cm["stage1"]["sha256"],
                        "commit": cm["commit"], "determinism": cm["determinism"], "sampling": cm["sampling"],
                        "checks_ok": cm["checks"]["frozen_params_unchanged"] and all(cm["checks"]["head_params_moved"].values())}
            run_info[f"{arm}_f{f}"] = info
        frames[arm] = pd.concat(parts)
    ids = sorted(frames["A"].index)
    assert len(ids) == 10805 and all(sorted(fr.index) == ids for fr in frames.values()), "OOF id sets differ"
    y = encode(frames["A"], ids)[0]
    for a in frames:
        assert (encode(frames[a], ids)[0] == y).all()
    pooled = {a: describe(*encode(frames[a], ids)) for a in frames}
    preds = {a: encode(frames[a], ids)[1][None, :] for a in frames}

    # B/D matched randomness
    det = {}
    for f in range(3):
        b, d = run_info[f"B_f{f}"]["determinism"], run_info[f"D_f{f}"]["determinism"]
        det[f] = {k: b[k] == d[k] for k in b}
    # stage-1 checkpoint provenance: B uses A's best.pt, D uses C's
    prov = {}
    for f in range(3):
        for crt, base in (("B", "A"), ("D", "C")):
            ck = OUT / f"{base}_f{f}_s42" / "best.pt"
            prov[f"{crt}_f{f}"] = run_info[f"{crt}_f{f}"]["stage1_sha256"] == hashlib.sha256(ck.read_bytes()).hexdigest()

    rng = np.random.default_rng(20261204)
    gid = np.array([manifest["groups"][i] for i in ids])
    group_ci, gmeta = bootstrap(y, preds, gid, rng)
    id_ci, _ = bootstrap(y, preds, np.arange(len(ids)), np.random.default_rng(20261205))
    flip = {name: flips(y, preds[a][0], preds[b][0]) for name, a, b in
            (("A->B", "A", "B"), ("A->C", "A", "C"), ("C->D", "C", "D"), ("B->D", "B", "D"), ("A->D", "A", "D"))}
    result = {"pooled": pooled, "per_fold": per_fold, "runs": run_info, "bd_determinism_equal": det,
              "crt_uses_exact_stage1_checkpoint": prov, "contrasts_group_bootstrap": group_ci,
              "contrasts_id_bootstrap": id_ci, "bootstrap": {"B": B, **gmeta, "unit": "fold-manifest duplicate group"},
              "flips_by_true_class": flip}
    (dest / "results.json").write_text(json.dumps(result, indent=2))
    pd.DataFrame(per_fold).to_csv(dest / "per_fold.csv", index=False)
    merged = pd.DataFrame({"id": ids, "fold": [manifest["folds"][i] for i in ids], "group": gid,
                           "label": frames["A"].loc[ids, "label"].to_numpy()})
    for a in frames:
        merged[f"pred_{a}"] = frames[a].loc[ids, "pred"].to_numpy()
        merged[f"prob_text_{a}"] = frames[a].loc[ids, "prob_text-sarcasm"].to_numpy()
    merged.to_csv(dest / "oof_predictions_all_arms.csv", index=False)
    print_summary(result, per_fold)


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
    dest = OUT / "analysis_final"
    dest.mkdir(parents=True, exist_ok=True)
    seeds = [42, 1, 2]
    arm_dirs = dict(a.split("=", 1) for a in args.arms)
    frames = {a: {s: load_preds(Path(pat.format(seed=s)) / "test_predictions.csv") for s in seeds} for a, pat in arm_dirs.items()}
    ids = sorted(frames["A"][42].index)
    assert len(ids) == 1504
    y = encode(frames["A"][42], ids)[0]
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
                             "text_tp": m["text"]["tp"], "text_fp": m["text"]["fp"], "text_fn": m["text"]["fn"],
                             "text_pred": m["text"]["predicted"], "confusion_matrix": m["confusion_matrix"],
                             "predicted_counts": m["predicted_counts"], "text_fp_by_true_class": m["text_fp_by_true_class"]})
        preds[a] = np.stack(preds[a])
    gid = test_groups(ids)
    group_ci, gmeta = bootstrap(y, preds, gid, np.random.default_rng(20261206))
    id_ci, _ = bootstrap(y, preds, np.arange(len(ids)), np.random.default_rng(20261207))
    per_seed_diff = {}
    for name, coef in CONTRASTS:
        if all(a in preds for a in coef):
            per_seed_diff[name] = [sum(v * next(r["macro_f1_4"] for r in per_seed if r["arm"] == a and r["seed"] == s)
                                       for a, v in coef.items()) for s in seeds]
    result = {"arms": arm_dirs, "per_seed": per_seed, "per_seed_contrasts": per_seed_diff,
              "contrasts_group_bootstrap": group_ci, "contrasts_id_bootstrap": id_ci,
              "bootstrap": {"B": B, **gmeta, "unit": "private-test duplicate group (caption or image md5)",
                            "seeds": "averaged inside each replicate"}}
    (dest / "results.json").write_text(json.dumps(result, indent=2))
    pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in per_seed]).to_csv(
        dest / "per_seed.csv", index=False)
    print(json.dumps({k: result[k] for k in ("per_seed_contrasts", "contrasts_group_bootstrap", "contrasts_id_bootstrap")}, indent=1))
    print(pd.read_csv(dest / "per_seed.csv")[["arm", "seed", "macro_f1_4", "accuracy", "text_precision", "text_recall",
                                              "text_f1", "text_tp", "text_fp", "text_pred", "image_f1"]].to_string())


def print_summary(result, per_fold):
    print(pd.DataFrame(per_fold).to_string())
    for a, m in result["pooled"].items():
        t = m["text"]
        print(f"{a}: macroF1 {m['macro_f1_4']:.4f} | acc {m['accuracy']:.4f} | text P {t['precision']:.3f} R {t['recall']:.3f} "
              f"F1 {t['f1']:.3f} TP {t['tp']} FP {t['fp']} FN {t['fn']} pred {t['predicted']} | pred counts {m['predicted_counts']}")
    print(json.dumps(result["contrasts_group_bootstrap"], indent=1))
    print("B/D determinism", result["bd_determinism_equal"], "| exact ckpt", result["crt_uses_exact_stage1_checkpoint"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["folds", "final"])
    p.add_argument("--arms", nargs="*", default=[])
    args = p.parse_args()
    (run_folds if args.stage == "folds" else run_final)(args)


if __name__ == "__main__":
    main()
