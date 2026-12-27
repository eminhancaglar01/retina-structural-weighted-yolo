"""Temel ve yapısal modelleri aynı FIVES doğrulama örneklerinde karşılaştırır."""

import math
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from evaluate_baseline_yolo26 import (
    FIXED_CONF, MIN_CONF, ThresholdValidator, best_threshold, plot_loss, plot_predictions, threshold_metrics,
)
from generate_gaps import write_csv, write_json
from train_baseline_yolo26 import DATA, OUTPUT as BASELINE, load_json, sha256
from train_structural_yolo import OUTPUT


class PerObjectValidator(ThresholdValidator):
    """Standart tespit metrikleriyle birlikte gerçek nesnenin yakalanma durumunu saklar."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.matched = {}

    def _process_batch(self, preds, batch):
        before = len(self.threshold_rows)
        metrics = super()._process_batch(preds, batch)
        if len(batch["cls"]):
            if len(batch["cls"]) != 1:
                raise ValueError("Doğrulama parçasında tek bir gerçek kopukluk beklenir.")
            key = Path(batch["im_file"]).resolve().relative_to(DATA.resolve()).as_posix()
            if key in self.matched:
                raise ValueError(f"Doğrulama görüntüsü birden fazla işlendi: {key}")
            self.matched[key] = any(correct and score >= FIXED_CONF
                                    for score, correct in self.threshold_rows[before:])
        return metrics


def evaluate(weights, project_name, positives, cutoff):
    validators = []

    def factory(*args, **kwargs):
        validator = PerObjectValidator(*args, **kwargs)
        validators.append(validator)
        return validator

    model = YOLO(str(weights))
    metrics = model.val(validator=factory, data=str(DATA / "data.yaml"), split="val", imgsz=512,
                        device=0, batch=8, workers=2, conf=MIN_CONF, plots=True,
                        project=str(OUTPUT), name=project_name)
    validator = validators[0]
    assert set(validator.matched) == set(positives)
    count = len(positives)
    prediction_rows = np.asarray(validator.threshold_rows, dtype=float).reshape(-1, 2)
    scores, correct = prediction_rows[:, 0], prediction_rows[:, 1].astype(bool)
    fixed = threshold_metrics(scores, correct, count, FIXED_CONF)
    assert fixed["tp"] == sum(validator.matched.values())
    detail = []
    for image, row in positives.items():
        detail.append({
            "goruntu": image, "kaynak": row["kaynak"], "tur": row["tur"], "boyut": row["boyut"],
            "S": row["S"], "ham_w": row["w"], "yuksek_onem": row["S"] >= cutoff,
            "tespit": validator.matched[image],
        })
    high = [row for row in detail if row["yuksek_onem"]]
    low = [row for row in detail if not row["yuksek_onem"]]
    total_w = sum(row["ham_w"] for row in detail)
    detected_w = sum(row["ham_w"] for row in detail if row["tespit"])
    measures = {
        "checkpoint_sha256": sha256(weights), "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map), "precision_ultralytics": float(metrics.box.mp),
        "recall_ultralytics": float(metrics.box.mr),
        "f1_ultralytics": float(metrics.box.f1[0]) if len(metrics.box.f1) else 0.0,
        "fixed_confidence": fixed, "best_f1_sweep": best_threshold(scores, correct, count),
        "weighted_recall": detected_w / total_w,
        "weighted_recall_numerator": detected_w, "weighted_recall_denominator": total_w,
        "high_group": {"n": len(high), "tp": sum(row["tespit"] for row in high),
                       "recall": sum(row["tespit"] for row in high) / len(high) if high else None},
        "other_group": {"n": len(low), "tp": sum(row["tespit"] for row in low),
                        "recall": sum(row["tespit"] for row in low) / len(low) if low else None},
    }
    write_csv(validator.save_dir / "ground_truth_detection.csv", detail, list(detail[0]))
    return measures, model, validator.save_dir, detail


def main():
    records = load_json(DATA / "annotations.json")
    training = [row["S"] for row in records if row["bolum"] == "train" and row["kutu_xyxy"] is not None]
    positives = {row["goruntu"]: row for row in records if row["bolum"] == "val" and row["kutu_xyxy"] is not None}
    cutoff = float(np.quantile(training, .75))
    baseline_weights = BASELINE / "main" / "weights" / "best.pt"
    baseline, _, _, baseline_rows = evaluate(baseline_weights, "baseline_validation", positives, cutoff)
    previous = load_json(BASELINE / "baseline_report.json")
    assert baseline["checkpoint_sha256"] == previous["checkpoint_sha256"]
    for key in ("tp", "fp", "fn"):
        assert baseline["fixed_confidence"][key] == previous["fixed_confidence"][key]
    assert math.isclose(baseline["map50_95"], previous["map50_95"], abs_tol=1e-5)
    run = OUTPUT / "main"
    structural, model, plot_folder, new_rows = evaluate(
        run / "weights" / "best.pt", "structural_validation", positives, cutoff,
    )
    training_report = load_json(run / "training_receipt.json")
    assert structural["checkpoint_sha256"] == training_report["best_sha256"]
    matched = []
    for old, new in zip(baseline_rows, new_rows, strict=True):
        assert old["goruntu"] == new["goruntu"]
        matched.append({k: v for k, v in old.items() if k != "tespit"} |
                       {"standart_tespit": old["tespit"], "yapisal_tespit": new["tespit"]})
    write_csv(OUTPUT / "paired_detections.csv", matched, list(matched[0]))
    plot_loss(run)
    plot_predictions(model, records, plot_folder)
    write_json(OUTPUT / "comparison.json", {
        "train_positive_count": len(training), "train_upper_quartile_S": cutoff,
        "train_at_or_above_threshold": sum(score >= cutoff for score in training),
        "validation_images": sum(row["bolum"] == "val" for row in records),
        "validation_positive_count": len(positives), "criterion": "mAP50–95",
        "fixed_confidence": FIXED_CONF, "matching_iou": 0.5, "sweep_min_confidence": MIN_CONF,
        "weighted_recall_weights": "ham w = 1 + 2S",
        "baseline": baseline, "structural": structural, "structural_training": training_report,
    })
    results = []
    for name, model_result in (("standart", baseline), ("yapisal", structural)):
        results.append({
            "model": name, **model_result["fixed_confidence"],
            "en_iyi_f1": model_result["best_f1_sweep"]["f1"],
            "en_iyi_f1_guven": model_result["best_f1_sweep"]["confidence"],
            **{k: model_result[k] for k in ("map50", "map50_95", "weighted_recall")},
            "yuksek_onem_n": model_result["high_group"]["n"],
            "yuksek_onem_recall": model_result["high_group"]["recall"],
        })
    write_csv(OUTPUT / "comparison.csv", results, list(results[0]))
    print(f"Karşılaştırma kaydedildi: {OUTPUT / 'comparison.json'}")


if __name__ == "__main__":
    main()
