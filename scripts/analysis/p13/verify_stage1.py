"""P13 pre-run checks for stage 1 (arms A and C), no training.

    VIMMSD_ENV=server python scripts/analysis/p13/verify_stage1.py --out data/server/outputs/p13_la_cw_crt/_checks/stage1_checks.json

For each fold: resolves the A and C configs exactly as the plan does, diffs them, rebuilds the splits and checks
integrity (train ∩ oof = ∅, train ∪ oof = official train, no duplicate group across train/oof, val = public test),
counts classes on the training portion, and checks numerically that the built loss equals
weighted-mean CE(logits + τ·log prior, y) with weight w[y], w ∝ 1/sqrt(n_c) (C) or none (A)."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from vimmsd.data.dataset import load_all_records
from vimmsd.training.losses import build_training_loss
from vimmsd.utils.config import load_config
from vimmsd.utils.experiments import expand_runs, load_plan


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plan", default="configs/experiments/p13_la_cw_crt_folds.yaml")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    plan = load_plan(args.plan)
    specs = {s.name: s for s in expand_runs(plan)}
    manifest = json.loads(Path("data/processed/empirical/splits/folds_k3_s42.json").read_text())
    report = {"plan": args.plan, "folds": {}}
    labels = None
    for f in range(3):
        cfgs = {arm: load_config(specs[f"{arm}_f{f}_s42"].config, specs[f"{arm}_f{f}_s42"].overrides) for arm in "AC"}
        fa, fc = flatten(cfgs["A"].to_dict()), flatten(cfgs["C"].to_dict())
        diff = {k: (fa.get(k), fc.get(k)) for k in sorted(set(fa) | set(fc)) if fa.get(k) != fc.get(k)}
        assert set(diff) == {"name", "loss.class_weight"}, diff
        cfg = cfgs["C"]
        labels = list(cfg.data.labels)
        recs = load_all_records(cfg)
        tr, oof, val = recs["train"], recs["oof"], recs["val"]
        tr_ids, oof_ids = {r["id"] for r in tr}, {r["id"] for r in oof}
        groups = manifest["groups"]
        tr_groups, oof_groups = {groups[i] for i in tr_ids}, {groups[i] for i in oof_ids}
        integrity = {
            "n_train": len(tr), "n_oof": len(oof), "n_val": len(val),
            "train_oof_overlap": len(tr_ids & oof_ids),
            "train_plus_oof_equals_manifest": tr_ids | oof_ids == set(manifest["folds"]),
            "oof_ids_all_in_fold": all(manifest["folds"][i] == f for i in oof_ids),
            "groups_shared_train_oof": len(tr_groups & oof_groups),
            "val_is_public_test": {r["id"] for r in val} == {r["id"] for r in recs["public_test"]},
        }
        assert integrity["train_oof_overlap"] == 0 and integrity["train_plus_oof_equals_manifest"]
        assert integrity["groups_shared_train_oof"] == 0 and integrity["val_is_public_test"]
        counts = [sum(r["label"] == c for r in tr) for c in range(len(labels))]
        torch.manual_seed(f)
        logits, y = torch.randn(64, 4), torch.randint(0, 4, (64,))
        y[:4] = torch.tensor([0, 1, 2, 3])
        n = torch.tensor(counts, dtype=torch.float)
        log_prior = (n / n.sum()).log()
        losses = {}
        for arm in "AC":
            loss_fn = build_training_loss(cfgs[arm], counts)
            got = float(loss_fn({"logits": logits}, {"labels": y})[0])
            w = (1 / n.sqrt()) / (1 / n.sqrt()).sum() * 4 if arm == "C" else torch.ones(4)
            per = F.cross_entropy(logits + 1.0 * log_prior, y, reduction="none")
            manual = float((w[y] * per).sum() / w[y].sum())
            wrong_order = float(F.cross_entropy(logits, y, weight=w) )  # LA omitted: must differ
            losses[arm] = {"built": got, "manual": manual, "abs_diff": abs(got - manual),
                           "differs_from_no_LA": abs(got - wrong_order) > 1e-4,
                           "class_weight": [float(v) for v in w]}
            assert abs(got - manual) < 1e-5, (arm, got, manual)
        report["folds"][f] = {"config_diff_A_vs_C": diff, "integrity": integrity,
                              "train_class_counts": dict(zip(labels, counts)),
                              "oof_class_counts": dict(zip(labels, [sum(r["label"] == c for r in oof) for c in range(4)])),
                              "loss_check": losses}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=1, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
