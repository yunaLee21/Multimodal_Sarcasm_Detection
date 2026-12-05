"""P14 classifier retraining (cRT, Kang et al. 2020) on a stage-1 checkpoint (arms B and F).
Copy of scripts/analysis/p13/crt.py (same procedure and defaults) plus: per-step loss curve, cached features saved
for the linear-probe analysis (--save-features), an explicit buffer check (incl. non-persistent buffers) and a record
of which stage-1 epoch best.pt holds.

    VIMMSD_ENV=server python scripts/analysis/p14/crt.py --run-dir data/server/outputs/p14_ce_crt/E_f0_s42 \
        --out-dir data/server/outputs/p14_ce_crt/F_f0_s42 --eval-split oof --save-features

Procedure (fixed before any cRT result was seen; reports/results/p14_ce_crt/PROTOCOL.md):
  1. Rebuild the model from the stage-1 run's resolved config.json and load its best.pt (the exact stage-1 checkpoint).
  2. Put the whole model in eval mode and run the unchanged forward path (encoders -> cross-attention fusion -> head) once
     over train / val / eval split, caching the pre-head vector z = fusion(encode(batch)) exactly as forward_outputs
     returns it. Check: the stage-1 head applied to cached z reproduces the forward-path logits, and the stage-1
     predictions reproduce <run-dir>/<eval-split>_predictions.csv.
  3. Freeze every parameter, reinitialise model.head (same Dropout-Linear-GELU-Dropout-Linear MLP, seed --crt-seed),
     and train only the head with standard cross-entropy (no LA, no class weight) and class-balanced sampling
     (each class drawn with probability 1/4, with replacement), AdamW, linear warmup/decay, AMP, grad clip 1.0.
  4. Fixed optimizer-step budget = --budget-passes x ceil(n_train / batch). Selection rule: the head after the last
     step. No held-out data (oof fold, public test, private test) is used to choose anything.
  5. Check that every non-head parameter is bit-identical to the stage-1 checkpoint and that every head parameter moved.
Inference: argmax of raw head logits (same rule as Phase 11 / arms A and C).
"""
import argparse
import hashlib
import json
import logging
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import get_linear_schedule_with_warmup

from vimmsd.data.dataset import ViMMSDCollator, build_datasets, stage_preprocessed_cache
from vimmsd.models.classifier import MODALITY_NEEDS, build_model
from vimmsd.models.heads import mlp
from vimmsd.training.metrics import compute_metrics, format_metrics
from vimmsd.utils.checkpoint import load_checkpoint
from vimmsd.utils.config import _to_config
from vimmsd.utils.env import git_commit
from vimmsd.utils.seed import set_seed

log = logging.getLogger("crt")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def state_digest(state):
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def extract(model, loader, device, use_amp, max_batches=None):
    """One pass of the unchanged forward path in eval mode. Returns ids, labels, z (pre-head), forward logits."""
    model.eval()
    ids, labels, zs, logits = [], [], [], []
    for b, batch in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            out = model.forward_outputs(batch)
        ids.extend(batch["ids"])
        labels.append(batch["labels"].cpu())
        zs.append(out["z"].detach().cpu())
        logits.append(out["logits"].detach().float().cpu())
    return {"ids": ids, "labels": torch.cat(labels), "z": torch.cat(zs), "logits": torch.cat(logits)}


@torch.no_grad()
def head_logits(head, z, device, use_amp, bs):
    # bs = eval_batch_size of the forward pass: fp16 GEMM results depend on batch shape
    head.eval()
    out = []
    for i in range(0, len(z), bs):
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            out.append(head(z[i:i + bs].to(device)).float().cpu())
    return torch.cat(out)


def predictions_frame(ids, labels, logits, label_names):
    probs = logits.softmax(-1).numpy()
    df = pd.DataFrame({"id": ids, "label": [label_names[i] for i in labels.tolist()],
                       "pred": [label_names[i] for i in logits.argmax(-1).tolist()]})
    for j, name in enumerate(label_names):
        df[f"prob_{name}"] = probs[:, j]
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True, help="stage-1 run dir with config.json and best.pt")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--eval-split", required=True, choices=["oof", "test"], help="oof (fold runs) | test (official split)")
    p.add_argument("--crt-seed", type=int, default=None, help="default: the stage-1 seed")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--budget-passes", type=float, default=5.0, help="steps = passes x ceil(n_train / batch)")
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--max-batches", type=int, default=None, help="smoke test only: cap feature extraction batches")
    p.add_argument("--max-steps", type=int, default=None, help="smoke test only: cap the cRT step budget")
    p.add_argument("--save-features", action="store_true", help="save cached z/logits of train and eval split (probes)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    run_dir, out_dir = Path(args.run_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved = json.loads((run_dir / "config.json").read_text())
    stage1_commit = resolved.pop("commit", None)
    cfg = _to_config(resolved)
    if cfg.data.get("image_augment") or cfg.data.get("augment", {}).get("file") or (cfg.data.get("augmentation") or {}).get("manifest"):
        sys.exit("cRT feature cache assumes train transform == eval transform (no augmentation)")
    if cfg.model.get("head", {}).get("type", "flat") != "flat":
        sys.exit("cRT here supports the flat head only")
    stage_preprocessed_cache(cfg)
    crt_seed = cfg.seed if args.crt_seed is None else args.crt_seed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.train.amp) and device.type == "cuda"
    labels = list(cfg.data.labels)
    ckpt = run_dir / "best.pt"

    set_seed(crt_seed)
    model = build_model(cfg)
    state = load_checkpoint(ckpt, model, map_location=device)
    model.to(device)
    needs_text, needs_image = MODALITY_NEEDS[cfg.model.modality]
    splits = ("train", "val", args.eval_split)
    datasets = build_datasets(cfg, needs_text, needs_image, splits=splits)
    collator = ViMMSDCollator(model.tokenizer, model.image_processor, cfg.data.max_length,
                              cfg.data.get("max_caption_length"),
                              (cfg.data.get("image_text") or {}).get("aux_max_length") or 96)

    # --- 2. feature cache through the unchanged forward path
    feats = {}
    for split in splits:
        loader = DataLoader(datasets[split], batch_size=cfg.train.eval_batch_size, shuffle=False,
                            num_workers=0, collate_fn=collator, pin_memory=device.type == "cuda")
        feats[split] = extract(model, loader, device, use_amp, args.max_batches)
        log.info("features %s: %s", split, tuple(feats[split]["z"].shape))
    old_head = model.head
    checks = {}
    for split in splits:
        rec = head_logits(old_head, feats[split]["z"], device, use_amp, cfg.train.eval_batch_size)
        checks[f"{split}_cached_head_vs_forward_max_abs_logit_diff"] = float((rec - feats[split]["logits"]).abs().max())
        checks[f"{split}_cached_head_vs_forward_argmax_agree"] = float((rec.argmax(-1) == feats[split]["logits"].argmax(-1)).float().mean())
    ref_csv = run_dir / f"{args.eval_split}_predictions.csv"
    if ref_csv.exists():
        ref = pd.read_csv(ref_csv).set_index("id")
        ref.index = ref.index.astype(str)
        mine = predictions_frame(feats[args.eval_split]["ids"], feats[args.eval_split]["labels"],
                                 feats[args.eval_split]["logits"], labels).set_index("id")
        common = mine.index.intersection(ref.index)
        checks["stage1_pred_csv_rows_compared"] = int(len(common))
        checks["stage1_pred_csv_pred_agree"] = float((mine.loc[common, "pred"] == ref.loc[common, "pred"]).mean())
        checks["stage1_pred_csv_label_agree"] = float((mine.loc[common, "label"] == ref.loc[common, "label"]).mean())
        pcols = [f"prob_{c}" for c in labels]
        checks["stage1_pred_csv_max_abs_prob_diff"] = float(np.abs(mine.loc[common, pcols].values - ref.loc[common, pcols].values).max())
    log.info("forward-path checks %s", checks)
    if any(v > 1e-2 for k, v in checks.items() if "max_abs_logit_diff" in k) or \
            any(v < 1.0 for k, v in checks.items() if k.endswith("argmax_agree")):
        sys.exit(f"cached features do not reproduce the forward path: {checks}")

    # --- 3. freeze everything, new head
    if args.save_features:
        torch.save({s: {"ids": feats[s]["ids"], "labels": feats[s]["labels"], "z": feats[s]["z"].half(),
                        "stage1_logits": feats[s]["logits"]} for s in ("train", args.eval_split)},
                   out_dir / "features.pt")
    model.requires_grad_(False)
    model.eval()
    frozen_before = {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith("head.")}
    buffers_before = {n: b.detach().clone() for n, b in model.named_buffers() if not n.startswith("head.")}
    stage1_head_digest = state_digest({k: v for k, v in model.state_dict().items() if k.startswith("head.")})
    torch.manual_seed(crt_seed)
    in_dim = old_head[1].in_features
    hidden, n_cls, dropout = old_head[1].out_features, old_head[4].out_features, old_head[0].p
    model.head = mlp(in_dim, hidden, n_cls, dropout).to(device)
    init_head = {k: v.detach().clone() for k, v in model.head.state_dict().items()}
    head = model.head
    trainable = [n for n, q in model.named_parameters() if q.requires_grad]
    assert trainable and all(n.startswith("head.") for n in trainable), trainable

    # --- class-balanced sampler over the stage-1 training portion
    y_train = feats["train"]["labels"]
    n_train = len(y_train)
    counts = Counter(y_train.tolist())
    weights = torch.tensor([1.0 / counts[int(c)] for c in y_train], dtype=torch.double)
    steps_per_pass = math.ceil(n_train / args.batch_size)
    steps = int(round(args.budget_passes * steps_per_pass))
    if args.max_steps:
        steps = min(steps, args.max_steps)
    gen = torch.Generator().manual_seed(crt_seed)
    sampler = WeightedRandomSampler(weights, num_samples=steps * args.batch_size, replacement=True, generator=gen)
    draw_idx = torch.tensor(list(iter(sampler)))
    # B and D in the same fold must share the draw sequence and the head initialisation (compared in analysis)
    draw_digest = hashlib.sha256(draw_idx.numpy().astype(np.int64).tobytes()).hexdigest()
    train_ids_digest = hashlib.sha256("\n".join(feats["train"]["ids"]).encode()).hexdigest()
    init_digest = state_digest(init_head)
    optim = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = get_linear_schedule_with_warmup(optim, int(steps * args.warmup_ratio), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    z_train = feats["train"]["z"]
    draws = Counter()
    first_step_grad = None
    head.train()
    frozen_modules_training = [n for n, m in model.named_modules() if n and not n.startswith("head") and m.training]
    losses, lrs = [], []
    for s in range(steps):
        idx = draw_idx[s * args.batch_size:(s + 1) * args.batch_size]
        zb, yb = z_train[idx].to(device), y_train[idx].to(device)
        draws.update(yb.tolist())
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            out = head(zb)
        loss = F.cross_entropy(out.float(), yb)
        scaler.scale(loss).backward()
        if s == 0:
            first_step_grad = {n: (None if q.grad is None else float(q.grad.abs().sum())) for n, q in model.named_parameters()
                               if n.startswith("head.") or q.grad is not None}
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        scaler.step(optim)
        scaler.update()
        sched.step()
        optim.zero_grad(set_to_none=True)
        losses.append(loss.item())
        lrs.append(sched.get_last_lr()[0])
        if (s + 1) % steps_per_pass == 0 or s + 1 == steps:
            log.info("step %d/%d | mean loss over last pass %.4f", s + 1, steps, float(np.mean(losses[-steps_per_pass:])))

    # --- 5. integrity checks
    after = model.state_dict()
    changed = [k for k, v in frozen_before.items() if not torch.equal(v, after[k])]
    buffers_after = dict(model.named_buffers())
    changed += [f"buffer:{n}" for n, b in buffers_before.items() if not torch.equal(b, buffers_after[n])]
    pd.DataFrame({"step": np.arange(1, len(losses) + 1), "loss": losses, "lr_after_step": lrs}).to_csv(
        out_dir / "loss_curve.csv", index=False)
    head_moved = {k: bool(not torch.equal(init_head[k], v)) for k, v in model.head.state_dict().items()}
    grad_ok = bool(head_moved) and all(first_step_grad.get(f"head.{n}") not in (None, 0.0) for n in head_moved)
    non_head_with_grad = [n for n, q in model.named_parameters() if not n.startswith("head.") and q.grad is not None]
    if changed or not all(head_moved.values()) or not grad_ok or non_head_with_grad or frozen_modules_training:
        sys.exit(f"integrity check failed: changed={changed[:5]} head_moved={head_moved} grad={first_step_grad} "
                 f"non_head_grad={non_head_with_grad[:5]}")

    # --- evaluation with the final head (selection rule: last step)
    results, metrics_all = {}, {}
    for split in ("val", args.eval_split):
        lg = head_logits(head, feats[split]["z"], device, use_amp, cfg.train.eval_batch_size)
        df = predictions_frame(feats[split]["ids"], feats[split]["labels"], lg, labels)
        df.to_csv(out_dir / f"{split}_predictions.csv", index=False)
        m = compute_metrics(feats[split]["labels"].tolist(), lg.argmax(-1).tolist(), labels)
        (out_dir / f"{split}_metrics.json").write_text(json.dumps(m, indent=2))
        metrics_all[split] = m
        log.info("cRT %s\n%s", split, format_metrics(m))
    torch.save({"head": model.head.state_dict(), "stage1_checkpoint": str(ckpt), "stage1_sha256": sha256_file(ckpt)},
               out_dir / "crt_head.pt")

    text_id = labels.index("text-sarcasm")
    uniq = {labels[c]: int(len(set(draw_idx[(y_train[draw_idx] == c)].tolist()))) for c in range(len(labels))}
    sampling = {
        "n_train": n_train, "train_class_counts": {labels[c]: int(counts[c]) for c in range(len(labels))},
        "steps": steps, "batch_size": args.batch_size, "total_draws": int(steps * args.batch_size),
        "expected_draws_per_class": steps * args.batch_size / len(labels),
        "observed_draws_per_class": {labels[c]: int(draws[c]) for c in range(len(labels))},
        "unique_examples_sampled": uniq,
        "text_repetition_rate_draws_per_unique": draws[text_id] / max(uniq["text-sarcasm"], 1),
        "text_coverage": uniq["text-sarcasm"] / max(counts[text_id], 1),
    }
    meta = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": git_commit(),
        "argv": sys.argv, "args": vars(args), "crt_seed": crt_seed,
        "stage1": {"run_dir": str(run_dir), "checkpoint": str(ckpt), "sha256": sha256_file(ckpt),
                   "commit": stage1_commit, "selected_epoch": state.get("epoch"),
                   "best_val_select": state.get("best_f1"), "seed": cfg.seed, "head_digest": stage1_head_digest,
                   "checkpoint_selection": cfg.train.get("checkpoint_selection", "best"), "epochs": cfg.train.epochs,
                   "checkpoint_is_final_epoch": state.get("epoch") == cfg.train.epochs - 1},
        "fold": dict(cfg.data.get("fold") or {}),
        "crt": {"loss": "cross_entropy (no LA, no class weight)", "sampler": "class-balanced, p(class)=1/K, with replacement",
                "optimizer": "AdamW", "lr": args.lr, "weight_decay": args.weight_decay, "warmup_ratio": args.warmup_ratio,
                "schedule": "linear warmup + linear decay", "grad_clip": 1.0, "amp": use_amp,
                "head": f"mlp({in_dim},{hidden},{n_cls},dropout={dropout}) reinitialised",
                "frozen_modules_mode": "eval (features cached from eval-mode forward pass)",
                "selection": "final step (no held-out selection)", "budget_passes": args.budget_passes},
        "checks": {**checks, "frozen_params_unchanged": not changed, "n_frozen_tensors": len(frozen_before),
                   "n_buffers_checked": len(buffers_before), "frozen_modules_in_train_mode": frozen_modules_training,
                   "head_params_moved": head_moved, "first_step_head_grad_abs_sum": first_step_grad,
                   "non_head_params_with_grad": non_head_with_grad},
        "sampling": sampling,
        "determinism": {"draw_sequence_sha256": draw_digest, "train_ids_order_sha256": train_ids_digest,
                        "init_head_sha256": init_digest},
        "head_boundary": "model.head = Dropout -> Linear(2048,512) -> GELU -> Dropout -> Linear(512,4). Everything that "
                         "produces z (PhoBERT, CLIP vision, input projections, cross-attention blocks incl. LayerNorms, "
                         "pooling, [t;i;t*i;|t-i|] concatenation) is frozen and run in eval mode.",
        "final_train_loss_last_pass": float(np.mean(losses[-steps_per_pass:])),
        "loss_per_pass": [float(np.mean(losses[i:i + steps_per_pass])) for i in range(0, len(losses), steps_per_pass)],
        "smoke": bool(args.max_batches or args.max_steps),
    }
    (out_dir / "crt_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    (out_dir / "sampling.json").write_text(json.dumps(sampling, indent=2, ensure_ascii=False))
    log.info("sampling %s", sampling)
    log.info("done -> %s", out_dir)


if __name__ == "__main__":
    main()
