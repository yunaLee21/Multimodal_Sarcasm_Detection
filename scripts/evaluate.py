"""Đánh giá checkpoint: python scripts/evaluate.py --config configs/fusion_concat.yaml [--split test]

--split test/val: xuất metrics, confusion matrix, file dự đoán (kèm xác suất) để phân tích lỗi.
--split public_test / private_test: xuất results.json theo định dạng nộp bài UIT DSC.
--prior-correction (hoặc eval.prior_correction trong config): ghi thêm bản hiệu chỉnh prior theo val, hậu tố _prior.
Với data.split=official, val = public test và test = private test nên metrics lấy qua --split val / test."""
import argparse
import json
import logging
from pathlib import Path

import pandas as pd
import torch

from vimmsd.data.dataset import (ViMMSDCollator, build_dataloaders, build_datasets, split_label_counts,
                                 stage_preprocessed_cache)
from vimmsd.models.classifier import MODALITY_NEEDS, build_model
from vimmsd.models.heads import compute_prior_shift
from vimmsd.training.metrics import compute_metrics, format_metrics, plot_confusion_matrix
from vimmsd.training.trainer import predict
from vimmsd.utils.checkpoint import load_checkpoint
from vimmsd.utils.config import load_config

SUBMISSION_PHASES = {"public_test": "dev", "private_test": "test"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", help="mặc định: <output_dir>/<tên config>/best.pt")
    parser.add_argument("--split", default="test", choices=["val", "test", "oof", "public_test", "private_test"])
    parser.add_argument("--override", nargs="*", default=[])
    parser.add_argument("--prior-correction", action="store_true",
                        help="chạy thêm bản hiệu chỉnh prior theo val (mặc định theo eval.prior_correction)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    cfg = load_config(args.config, args.override)
    stage_preprocessed_cache(cfg)
    output_dir = Path(cfg.paths.output_dir) / cfg.name
    ckpt = Path(args.checkpoint) if args.checkpoint else output_dir / "best.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(cfg)
    load_checkpoint(ckpt, model, map_location=device)
    model.to(device)

    needs_text, needs_image = MODALITY_NEEDS[cfg.model.modality]
    datasets = build_datasets(cfg, needs_text, needs_image, splits=(args.split,))
    if args.split not in datasets:
        raise FileNotFoundError(f"không tìm thấy dữ liệu cho split {args.split}")
    aux_max_length = (cfg.data.get("image_text") or {}).get("aux_max_length") or 96
    collator = ViMMSDCollator(model.tokenizer, model.image_processor, cfg.data.max_length,
                              cfg.data.get("max_caption_length"), aux_max_length)
    loader = build_dataloaders(cfg, datasets, collator)[args.split]
    use_amp = cfg.train.amp and device.type == "cuda"
    labels = list(cfg.data.labels)
    texts = {r["id"]: r["caption"] for r in datasets[args.split].records}
    report(predict(model, loader, device, use_amp=use_amp), args.split, labels, texts, output_dir, cfg.name)

    # hiệu chỉnh prior (eval.prior_correction hoặc --prior-correction): dịch logit theo phân bố lớp của val
    # (public test) so với train, theo từng tầng của head; kết quả ghi thêm file hậu tố _prior
    if args.prior_correction or (cfg.get("eval") or {}).get("prior_correction"):
        counts = split_label_counts(cfg, ("train", "val"))
        model.set_prior_shift(compute_prior_shift(model.head_type, counts["train"], counts["val"], labels))
        print(f"hiệu chỉnh prior: train {counts['train']} -> val {counts['val']}")
        report(predict(model, loader, device, use_amp=use_amp), args.split, labels, texts, output_dir, cfg.name,
               suffix="_prior")


def report(out, split, labels, texts, output_dir, name, suffix=""):
    if split in SUBMISSION_PHASES:
        results = {"results": {i: labels[p] for i, p in zip(out["ids"], out["preds"])},
                   "phase": SUBMISSION_PHASES[split]}
        path = output_dir / f"results{suffix}.json"
        path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"đã ghi {len(out['ids'])} dự đoán vào {path}")
        return

    metrics = compute_metrics(out["labels"], out["preds"], labels)
    print(f"== {split}{suffix}\n" + format_metrics(metrics))
    (output_dir / f"{split}_metrics{suffix}.json").write_text(json.dumps(metrics, indent=2))
    plot_confusion_matrix(metrics["confusion_matrix"], labels,
                          output_dir / f"confusion_matrix_{split}{suffix}.png", title=f"{name} ({split}{suffix})")

    df = pd.DataFrame({"id": out["ids"], "label": [labels[i] for i in out["labels"]],
                       "pred": [labels[i] for i in out["preds"]]})
    df["caption"] = df["id"].map(texts)
    for j, label in enumerate(labels):
        df[f"prob_{label}"] = out["probs"][:, j].numpy()
    df.to_csv(output_dir / f"{split}_predictions{suffix}.csv", index=False)
    print(f"đã ghi kết quả vào {output_dir}")

if __name__ == "__main__":
    main()
