"""P14 pre-run checks for stage 1 (arms A = LA tau 1, E = plain CE), no training.

    VIMMSD_ENV=server python scripts/analysis/p14/verify_stage1.py --out data/server/outputs/p14_ce_crt/_checks/stage1_checks.json

For each fold: resolves the A and E configs exactly as the plan does, diffs them (only name and loss.name may differ),
rebuilds the splits and checks integrity (train ∩ oof = ∅, train ∪ oof = official train, no duplicate group across
train/oof, val = public test), counts classes on the training portion, checks numerically that the built loss is
CE(logits + log prior, y) for A and CE(logits, y) for E (tau ignored), that the stage-1 train sampler is the natural
one (no sampler object -> DataLoader shuffle, one permutation per epoch, so each class is drawn exactly n_c times),
and that the fixed-budget selection settings are in force (20 epochs, no early stopping, final checkpoint)."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from vimmsd.data.dataset import build_train_sampler, load_all_records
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
    p.add_argument("--plan", default="configs/experiments/p14_ce_crt_folds.yaml")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    plan = load_plan(args.plan)
    specs = {s.name: s for s in expand_runs(plan)}
    manifest = json.loads(Path("data/processed/empirical/splits/folds_k3_s42.json").read_text())
    report = {"plan": args.plan, "folds": {}}
    labels = None
    for f in range(3):
        cfgs = {arm: load_config(specs[f"{arm}_f{f}_s42"].config, specs[f"{arm}_f{f}_s42"].overrides) for arm in "AE"}
        fa, fc = flatten(cfgs["A"].to_dict()), flatten(cfgs["E"].to_dict())
        diff = {k: (fa.get(k), fc.get(k)) for k in sorted(set(fa) | set(fc)) if fa.get(k) != fc.get(k)}
        assert set(diff) == {"name", "loss.name"}, diff
        assert diff["loss.name"] == ("logit_adjustment", "ce"), diff
        cfg = cfgs["E"]
        for arm in "AE":
            t = cfgs[arm].train
            assert (t.epochs, t.early_stop_patience, t.checkpoint_selection, t.eval_test) == (20, 0, "last", False)
            assert cfgs[arm].loss.class_weight is None and cfgs[arm].data.sampler == "random"
            assert not cfgs[arm].data.image_augment and not cfgs[arm].loss.mixup_alpha
            assert cfgs[arm].train.get("steps_per_epoch") is None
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

        class _DS:  # what build_dataloaders passes: the training dataset (labels + records, no augmentation)
            records = tr
            labels = [r["label"] for r in tr]

            def __len__(self):
                return len(tr)
        sampler = build_train_sampler(_DS(), len(labels), cfg.data.sampler, cfg.data.get("sampler_power"), None, cfg.seed)
        natural = {"sampler_object": repr(sampler), "dataloader_shuffle": sampler is None,
                   "draws_per_class_per_epoch": dict(zip(labels, counts)),
                   "class_share": dict(zip(labels, [c / len(tr) for c in counts]))}
        assert sampler is None
        torch.manual_seed(f)
        logits, y = torch.randn(64, 4), torch.randint(0, 4, (64,))
        y[:4] = torch.tensor([0, 1, 2, 3])
        n = torch.tensor(counts, dtype=torch.float)
        log_prior = (n / n.sum()).log()
        losses = {}
        for arm in "AE":
            loss_fn = build_training_loss(cfgs[arm], counts)
            got = float(loss_fn({"logits": logits}, {"labels": y})[0])
            shift = log_prior if arm == "A" else torch.zeros(4)
            manual = float(F.cross_entropy(logits + shift, y))
            other = float(F.cross_entropy(logits + (torch.zeros(4) if arm == "A" else log_prior), y))
            losses[arm] = {"built": got, "manual": manual, "abs_diff": abs(got - manual),
                           "formula": "CE(logits + log prior, y)" if arm == "A" else "CE(logits, y)",
                           "differs_from_other_arm": abs(got - other) > 1e-4, "loss_class": type(loss_fn.base).__name__
                           if hasattr(loss_fn, "base") else type(loss_fn).__name__}
            assert losses[arm]["differs_from_other_arm"]
            assert abs(got - manual) < 1e-5, (arm, got, manual)
        report["folds"][f] = {"config_diff_A_vs_E": diff, "integrity": integrity,
                              "train_class_counts": dict(zip(labels, counts)), "stage1_sampling": natural,
                              "oof_class_counts": dict(zip(labels, [sum(r["label"] == c for r in oof) for c in range(4)])),
                              "loss_check": losses}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=1, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
