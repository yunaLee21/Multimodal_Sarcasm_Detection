"""Audit the original Kaggle Phase 11 runs (commit 3a1b3c7) against the controlled rerun.

Reads results/p11_kaggle_original/ (CE, LA, Mixup x seeds 42/1/2 plus the seed-42 calibration) and the
controlled rerun exports results/ca_{ce,la}_s*_test_predictions.csv. Writes three tables to
reports/paper_srw/tables/:
  p11_kaggle_original_runs.csv         resolved settings, selected epoch and recomputed test metrics per run
  p11_kaggle_original_paired_ci.csv    paired bootstrap deltas (same test IDs, seed-averaged)
  p11_kaggle_original_calibration.csv  the seed-42 class multipliers applied to every LA seed
"""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"
ORIGINAL = RESULTS / "p11_kaggle_original"
OUT = ROOT / "reports/paper_srw/tables"
SEEDS = (42, 1, 2)
CLASSES = ("not", "text", "image", "multi")
LABELS = {f"{name}-sarcasm": i for i, name in enumerate(CLASSES)}
PROB_COLUMNS = [f"prob_{name}-sarcasm" for name in CLASSES]
ARMS = {
    "orig_ce": ("fusion_cross_attn_frozen", None),
    "orig_la": ("fusion_cross_attn_frozen_logit_adjustment", None),
    "orig_mixup": ("fusion_cross_attn_frozen_mixup", None),
    "rerun_ce": (None, "ca_ce"),
    "rerun_la": (None, "ca_la"),
}
COMPARISONS = (
    ("orig_la", "orig_ce"),
    ("rerun_la", "rerun_ce"),
    ("orig_la", "rerun_la"),
    ("rerun_ce", "orig_ce"),
)
METRICS = ("macro_f1_4", "macro_f1_3", "accuracy", "f1_text", "f1_image")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = sorted(csv.DictReader(handle), key=lambda r: int(r["id"]))
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate sample ID in {path}")
    return rows


def prediction_path(arm, seed):
    original, rerun = ARMS[arm]
    if original:
        return ORIGINAL / f"{original}_s{seed}" / "test_predictions.csv"
    return RESULTS / f"{rerun}_s{seed}_test_predictions.csv"


def scores(labels, predictions):
    matrix = np.bincount(4 * labels + predictions, minlength=16).reshape(4, 4)
    correct = np.diag(matrix)
    support, predicted = matrix.sum(1), matrix.sum(0)
    f1 = 2 * correct / np.maximum(support + predicted, 1)
    return {
        "macro_f1_4": f1.mean(),
        "macro_f1_3": f1[[0, 2, 3]].mean(),
        "accuracy": correct.sum() / support.sum(),
        "f1_text": f1[1],
        "f1_image": f1[2],
    }, matrix


def load():
    reference = None
    predictions = {}
    for arm in ARMS:
        for seed in SEEDS:
            rows = read_csv(prediction_path(arm, seed))
            ids = [r["id"] for r in rows]
            gold = [LABELS[r["label"]] for r in rows]
            if reference is None:
                reference = (ids, gold)
            if (ids, gold) != reference:
                raise ValueError(f"Different test IDs or labels in {arm}, seed {seed}")
            predictions[arm, seed] = np.array([LABELS[r["pred"]] for r in rows])
    labels = np.array(reference[1])
    if np.bincount(labels).tolist() != [458, 7, 40, 999]:
        raise ValueError("Unexpected private-test class counts")
    return labels, predictions


def write_table(name, header, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def fmt(x):
    return f"{x:.6f}"


def run_table(labels, predictions):
    rows = []
    for arm in ("orig_ce", "orig_la", "orig_mixup"):
        for seed in SEEDS:
            run_dir = ORIGINAL / f"{ARMS[arm][0]}_s{seed}"
            config = json.loads((run_dir / "config.json").read_text())
            stored = json.loads((run_dir / "test_metrics.json").read_text())
            history = json.loads((run_dir / "history.json").read_text())
            metric, matrix = scores(labels, predictions[arm, seed])
            if abs(metric["macro_f1_4"] - stored["macro_f1"]) > 1e-6:
                raise ValueError(f"Recomputed macro-F1 differs from test_metrics.json in {run_dir}")
            best_epoch = 1 + int(np.argmax([h["val_select"] for h in history]))
            rows.append([
                arm, seed, config["commit"], config["env"], config["train"]["lr_head"],
                config["train"]["weight_decay"], config["model"]["dropout"],
                config["train"]["early_stop_patience"], config["loss"]["name"], config["loss"]["tau"],
                config["loss"]["mixup_alpha"], best_epoch, len(history),
                *(fmt(metric[m]) for m in METRICS),
                matrix[:, 1].sum(), matrix[1, 1], matrix[:, 2].sum(), matrix[2, 2],
            ])
    write_table(
        "p11_kaggle_original_runs.csv",
        ["arm", "seed", "commit", "env", "lr_head", "weight_decay", "dropout", "patience", "loss", "tau",
         "mixup_alpha", "selected_epoch", "epochs_run", *METRICS,
         "text_predicted", "text_correct", "image_predicted", "image_correct"],
        rows,
    )


def paired_table(labels, predictions):
    rng = np.random.default_rng(20261201)
    indices = rng.integers(0, len(labels), size=(10_000, len(labels)))

    def seed_mean(arm, idx):
        values = [scores(labels[idx], predictions[arm, seed][idx])[0] for seed in SEEDS]
        return {m: np.mean([v[m] for v in values]) for m in METRICS}, values

    rows = []
    full = np.arange(len(labels))
    for arm, reference in COMPARISONS:
        (point_a, seeds_a), (point_b, seeds_b) = seed_mean(arm, full), seed_mean(reference, full)
        boot = np.array([[a[m] - b[m] for m in METRICS]
                         for a, b in ((seed_mean(arm, i)[0], seed_mean(reference, i)[0]) for i in indices)])
        low, high = np.percentile(boot, [2.5, 97.5], axis=0)
        for j, m in enumerate(METRICS):
            rows.append([arm, reference, m, fmt(point_a[m] - point_b[m]), fmt(low[j]), fmt(high[j]),
                         *(fmt(sa[m] - sb[m]) for sa, sb in zip(seeds_a, seeds_b))])
    write_table(
        "p11_kaggle_original_paired_ci.csv",
        ["model", "reference", "metric", "delta", "ci95_low", "ci95_high", "delta_s42", "delta_s1", "delta_s2"],
        rows,
    )


def calibration_table(labels):
    calibrated = ORIGINAL / "fusion_cross_attn_frozen_logit_adjustment_s42_calibrated"
    alpha = np.array(json.loads((calibrated / "calibration.json").read_text())["alpha"])
    stored = json.loads((calibrated / "test_metrics.json").read_text())["macro_f1"]
    rows = []
    for seed in SEEDS:
        run = read_csv(ORIGINAL / f"fusion_cross_attn_frozen_logit_adjustment_s{seed}" / "test_predictions.csv")
        probs = np.array([[float(r[c]) for c in PROB_COLUMNS] for r in run])
        before = scores(labels, probs.argmax(1))[0]
        after = scores(labels, (probs * alpha).argmax(1))[0]
        if seed == 42 and abs(after["macro_f1_4"] - stored) > 1e-6:
            raise ValueError("Calibrated seed-42 macro-F1 does not match the stored value")
        rows.append([seed, "seed 42 (tuned on val)" if seed == 42 else "transferred from seed 42",
                     *(fmt(x) for x in alpha), *(fmt(v[m]) for v in (before, after)
                                                for m in ("macro_f1_4", "macro_f1_3", "accuracy"))])
    write_table(
        "p11_kaggle_original_calibration.csv",
        ["seed", "alpha_source", *(f"alpha_{c}" for c in CLASSES),
         "macro_f1_4_before", "macro_f1_3_before", "accuracy_before",
         "macro_f1_4_after", "macro_f1_3_after", "accuracy_after"],
        rows,
    )


def main():
    labels, predictions = load()
    run_table(labels, predictions)
    paired_table(labels, predictions)
    calibration_table(labels)


if __name__ == "__main__":
    main()
