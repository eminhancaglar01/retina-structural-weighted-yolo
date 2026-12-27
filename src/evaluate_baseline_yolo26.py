"""Temel modelin en iyi ağırlığını FIVES doğrulama parçalarında değerlendirir."""

import argparse

import numpy as np
from PIL import Image
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import box_iou

from analyze_topology import TRAIN_DIR
from generate_gaps import write_csv, write_json
from prepare_yolo_gap_pilot import patch, sha256
from train_baseline_yolo26 import DATA, OUTPUT, load_json, loss_rows

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


FIXED_CONF = 0.25
MIN_CONF = 0.001
IOU = 0.5


def match_in_confidence_order(iou, confidence):
    correct = np.zeros(len(confidence), dtype=bool)
    used = np.zeros(iou.shape[0], dtype=bool)
    for index in np.argsort(-confidence, kind="stable"):
        available = np.flatnonzero((iou[:, index] >= IOU) & ~used)
        if len(available):
            best = available[np.argmax(iou[available, index])]
            used[best] = True
            correct[index] = True
    return correct


class ThresholdValidator(DetectionValidator):
    """Standart mAP hesabına ek olarak güven eşiği taramasına veri sağlar."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.threshold_rows = []
        self.ground_truths = 0

    def _process_batch(self, preds, batch):
        standard = super()._process_batch(preds, batch)
        scores = preds["conf"].detach().cpu().numpy()
        ious = box_iou(batch["bboxes"], preds["bboxes"]).detach().cpu().numpy()
        flags = match_in_confidence_order(ious, scores)
        self.threshold_rows.extend(zip(scores.tolist(), flags.tolist(), strict=True))
        self.ground_truths += len(batch["cls"])
        return standard


def threshold_metrics(scores, correct, ground_truths, threshold):
    keep = scores >= threshold
    tp = int(correct[keep].sum())
    n = int(keep.sum())
    return {
        "confidence": float(threshold), "iou": IOU, "tp": tp, "fp": n-tp, "fn": ground_truths-tp,
        "precision": tp/n if n else 0.0, "recall": tp/ground_truths if ground_truths else 0.0,
        "f1": 2*tp/(n+ground_truths) if n+ground_truths else 0.0,
    }


def best_threshold(scores, flags, ground_truths):
    if not len(scores):
        return threshold_metrics(scores, flags, ground_truths, 1.0)
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    ends = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])
    f1 = 2 * np.cumsum(flags[order])[ends] / (ends + 1 + ground_truths)
    return threshold_metrics(scores, flags, ground_truths, ranked[ends[int(f1.argmax())]])


def plot_loss(run):
    rows = loss_rows(run)
    metrics = [key.removeprefix("train/") for key in rows[0] if key.startswith("train/") and "loss" in key]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.3 * len(metrics), 3.6), squeeze=False,
                             layout="constrained")
    epochs = [r["epoch"] for r in rows]
    for ax, key in zip(axes[0], metrics, strict=True):
        for prefix, title, color in (("train", "Eğitim", "#125d8a"), ("val", "Doğrulama", "#b53c29")):
            column = f"{prefix}/{key}"
            if column in rows[0]:
                ax.plot(epochs, [row[column] for row in rows], color=color, label=title)
        ax.set(title=key, xlabel="Epoch")
        ax.grid(alpha=.22)
        ax.legend()
    fig.suptitle("YOLO26n · Eğitim ve doğrulama kayıpları")
    fig.savefig(run / "loss_curves.png", dpi=210)
    plt.close(fig)


def plot_predictions(model, records, folder):
    by_group = {kind: sorted((r for r in records if r["bolum"] == "val" and r.get("tur") == kind),
                             key=lambda r: r["goruntu"]) for kind in ("normal", "dallanma_yakini", None)}
    examples = [group[index] for group in by_group.values() for index in (0, len(group)//2)]
    predictions = model.predict([str(DATA / r["goruntu"]) for r in examples],
                                imgsz=512, device=0, conf=FIXED_CONF, verbose=False)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.2), layout="constrained")
    for ax, row, pred in zip(axes.flat, examples, predictions, strict=True):
        with Image.open(TRAIN_DIR / "Original" / row["kaynak"]) as photo:
            rgb = patch(np.asarray(photo.convert("RGB")), row["parca_sol_ust_xy"])
        ax.imshow(rgb)
        if row["kutu_xyxy"]:
            x0, y0, x1, y1 = row["kutu_xyxy"]
            ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, ec="#5bff73", lw=1.25))
        for x0, y0, x1, y1, score, _ in pred.boxes.data.cpu().tolist():
            ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, ec="#ff5656", lw=1.25))
            ax.text(x0, max(4, y0-3), f"{score:.2f}", color="white", fontsize=7,
                    bbox={"fc": "#9c2626", "ec": "none", "pad": 1})
        kind = {"normal": "Normal", "dallanma_yakini": "Dallanma yakını", None: "Negatif"}[row.get("tur")]
        ax.set_title(f"{row['kaynak']} · {kind}", fontsize=10)
        ax.axis("off")
    fig.suptitle("Doğrulama tahminleri · Gerçek kutu yeşil · Tahmin kırmızı · Güven ≥ 0,25", fontsize=14)
    fig.savefig(folder / "validation_predictions.png", dpi=220, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="main")
    args = parser.parse_args()
    run = OUTPUT / args.run
    receipt = load_json(run / "training_receipt.json")
    records = load_json(DATA / "annotations.json")
    weights = run / "weights" / "best.pt"
    holder = []

    def validator_factory(*args, **kwargs):
        validator = ThresholdValidator(*args, **kwargs)
        holder.append(validator)
        return validator

    model = YOLO(str(weights))
    metrics = model.val(validator=validator_factory, data=str(DATA / "data.yaml"), split="val",
                        device=0, imgsz=512, batch=min(receipt["batch_actual"]), workers=2,
                        conf=MIN_CONF, plots=True, project=str(OUTPUT), name="best_validation")
    validator = holder[0]
    expected = sum(row["bolum"] == "val" and row["kutu_xyxy"] is not None for row in records)
    if validator.ground_truths != expected:
        raise ValueError(f"Doğrulama gerçek kutu sayısı uyuşmuyor: {validator.ground_truths}, beklenen {expected}.")
    prediction_rows = np.asarray(validator.threshold_rows, dtype=float).reshape(-1, 2)
    scores, correct = prediction_rows[:, 0], prediction_rows[:, 1].astype(bool)
    final = {
        "run": args.run, "best_epoch": receipt["best_epoch"],
        "criterion": "Doğrulama mAP50–95 (Ultralytics fitness)",
        "training_fitness": receipt["best_fitness"],
        "precision_ultralytics": float(metrics.box.mp), "recall_ultralytics": float(metrics.box.mr),
        "f1_ultralytics": float(metrics.box.f1[0]) if len(metrics.box.f1) else 0.0,
        "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map),
        "fixed_confidence": threshold_metrics(scores, correct, expected, FIXED_CONF),
        "best_f1_sweep": best_threshold(scores, correct, expected),
        "threshold_method": "IoU 0,50; görüntü başına güven sıralı bire bir eşleştirme; güven >= 0,001.",
        "checkpoint_sha256": sha256(weights), "last_checkpoint_sha256": sha256(run / "weights" / "last.pt"),
        "validation_images": sum(row["bolum"] == "val" for row in records), "validation_objects": expected,
        "training": receipt,
    }
    evaluations = [{"operating_point": key, **final[key]} for key in ("fixed_confidence", "best_f1_sweep")]
    write_csv(validator.save_dir / "f1_operating_points.csv", evaluations, list(evaluations[0]))
    plot_loss(run)
    plot_predictions(model, records, validator.save_dir)
    write_json(OUTPUT / "baseline_report.json", final)
    print(final, flush=True)


if __name__ == "__main__":
    main()
