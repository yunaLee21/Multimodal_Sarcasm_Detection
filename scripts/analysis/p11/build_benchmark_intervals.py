"""Rebuild the Phase 11 private-test tables from the repository prediction exports."""

import csv
import io
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"
OUT = ROOT / "reports/paper_srw/tables"
ARCHIVE = RESULTS / "phase11_caption_la.20261122T154548Z.tar.gz"
MODELS = ("caption_la", "ca_ce", "ca_la")
SEEDS = (42, 1, 2)
CLASSES = ("not", "text", "image", "multi")
LABELS = {f"{name}-sarcasm": i for i, name in enumerate(CLASSES)}
METRICS = ("macro_f1_4", "macro_f1_3", "accuracy", "weighted_f1")
CLASS_METRICS = ("precision", "recall", "f1")


def read_predictions(handle):
    rows = list(csv.DictReader(handle))
    pairs = {r["id"]: (LABELS[r["label"]], LABELS[r["pred"]]) for r in rows}
    if len(pairs) != len(rows):
        raise ValueError("Duplicate sample ID")
    return pairs


def load_predictions():
    reference = None
    runs = []
    with tarfile.open(ARCHIVE) as archive:
        for model in MODELS:
            for seed in SEEDS:
                if model == "caption_la":
                    member = f"phase11_caption_la/p11_caption_la_s{seed}/test_predictions.csv"
                    with io.TextIOWrapper(archive.extractfile(member)) as handle:
                        pairs = read_predictions(handle)
                else:
                    path = RESULTS / f"{model}_s{seed}_test_predictions.csv"
                    with path.open(encoding="utf-8", newline="") as handle:
                        pairs = read_predictions(handle)
                gold = {key: label for key, (label, _) in pairs.items()}
                if reference is None:
                    reference = gold
                if gold != reference:
                    raise ValueError(f"Different test IDs or labels in {model}, seed {seed}")
                runs.append([pairs[key][1] for key in reference])

    labels = np.array(list(reference.values()))
    if np.bincount(labels).tolist() != [458, 7, 40, 999]:
        raise ValueError("Unexpected private-test class counts")
    return labels, np.asarray(runs)


def ratio(numerator, denominator):
    return numerator / np.maximum(denominator, 1)


def scores(matrix):
    correct = np.diagonal(matrix, axis1=-2, axis2=-1)
    support = matrix.sum(axis=-1)
    predicted = matrix.sum(axis=-2)
    precision = ratio(correct, predicted)
    recall = ratio(correct, support)
    f1 = ratio(2 * correct, support + predicted)
    total = support.sum(axis=-1)
    overall = np.stack(
        [f1.mean(axis=-1), f1[..., [0, 2, 3]].mean(axis=-1),
         ratio(correct.sum(axis=-1), total),
         ratio((f1 * support).sum(axis=-1), total)], axis=-1,
    )
    return overall, np.stack([precision, recall, f1], axis=-1)


def write_table(name, header, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def summary(values):
    return [f"{x:.6f}" for x in (values.mean(), values.std(ddof=1))]


def main():
    labels, predictions = load_predictions()
    codes = 4 * labels + predictions
    shape = (len(MODELS), len(SEEDS), 4, 4)
    observed = np.stack([np.bincount(run, minlength=16) for run in codes]).reshape(shape)
    overall, per_class = scores(observed)
    bootstrap = np.empty((10_000, *shape), dtype=int)
    rng = np.random.default_rng(20261122)
    for replicate in bootstrap:
        indices = rng.integers(0, len(labels), len(labels))
        replicate[:] = np.stack([
            np.bincount(run[indices], minlength=16) for run in codes
        ]).reshape(shape)
    overall_boot, class_boot = scores(bootstrap)

    write_table(
        "benchmark_p11.csv", ["model", "metric", "mean", "seed_sd", *SEEDS],
        ([model, metric, *summary(overall[i, :, j]), *overall[i, :, j]]
         for i, model in enumerate(MODELS) for j, metric in enumerate(METRICS)),
    )
    write_table(
        "benchmark_p11_per_class.csv",
        ["model", "class", "support", "precision_mean", "precision_seed_sd",
         "recall_mean", "recall_seed_sd", "f1_mean", "f1_seed_sd",
         "correct_s42", "correct_s1", "correct_s2",
         "predicted_s42", "predicted_s1", "predicted_s2"],
        ([model, label, observed[i, 0, c].sum(),
          *(value for j in range(3) for value in summary(per_class[i, :, c, j])),
          *observed[i, :, c, c], *observed[i, :, :, c].sum(axis=1)]
         for i, model in enumerate(MODELS) for c, label in enumerate(CLASSES)),
    )

    rows = []
    for a, b in ((2, 0), (2, 1), (1, 0)):
        for j, metric in enumerate(METRICS):
            rows.append(delta_row(a, b, "all", metric, overall[:, :, j], overall_boot[..., j]))
        for c, label in enumerate(CLASSES):
            for j, metric in enumerate(CLASS_METRICS):
                rows.append(delta_row(a, b, label, metric, per_class[:, :, c, j], class_boot[..., c, j]))
    write_table(
        "benchmark_p11_paired_ci.csv",
        ["model", "reference", "class", "metric", "delta", "ci95_low", "ci95_high",
         "delta_s42", "delta_s1", "delta_s2"], rows,
    )
    write_table(
        "benchmark_p11_confusion.csv", ["model", "seed", "gold", *CLASSES],
        ([model, seed, label, *observed[i, s, c]]
         for i, model in enumerate(MODELS) for s, seed in enumerate(SEEDS)
         for c, label in enumerate(CLASSES)),
    )


def delta_row(a, b, label, metric, observed, bootstrap):
    per_seed = observed[a] - observed[b]
    lower, upper = np.percentile((bootstrap[:, a] - bootstrap[:, b]).mean(axis=-1), [2.5, 97.5])
    return [MODELS[a], MODELS[b], label, metric,
            *(f"{x:.6f}" for x in (per_seed.mean(), lower, upper, *per_seed))]


if __name__ == "__main__":
    main()
