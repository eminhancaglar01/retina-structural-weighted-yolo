"""Standart YOLO26n koşullarında yapısal ağırlıklı modeli eğitir."""

import argparse
import json
import shutil
from functools import partial
from time import perf_counter

import torch
from ultralytics import YOLO, __version__
from ultralytics.utils import YAML

from generate_gaps import write_csv, write_json
from structural_yolo_loss import StructuralTrainer, TargetWeights, normalized_annotations
from train_baseline_yolo26 import DATA, INITIAL, OUTPUT as BASELINE, load_json, loss_rows, sha256


OUTPUT = BASELINE.parent / "structural_yolo26"


def experiment_inputs():
    reproduction = load_json(BASELINE / "reproduction.json")
    data = reproduction["data"]
    if __version__ != reproduction["ultralytics"] or __version__ != "8.4.228":
        raise ValueError("Ultralytics sürümü standart deneyle eşleşmiyor.")
    for path, digest in (
        (INITIAL, reproduction["initial_sha256"]),
        (DATA / "source_split.json", data["ayrim_sha256"]),
        (DATA / "annotations.json", data["etiket_manifest_sha256"]),
        (DATA / "data.yaml", reproduction["data_yaml_sha256"]),
    ):
        if sha256(path) != digest:
            raise ValueError(f"Standart deneyin SHA-256 kaydıyla uyuşmuyor: {path}")
    args = YAML.load(BASELINE / "main" / "args.yaml")
    for key, expected in (("epochs", 50), ("batch", 8), ("imgsz", 512), ("seed", 42), ("amp", "bf16")):
        if args[key] != expected:
            raise ValueError(f"Standart deney ayarı uyuşmuyor: {key}")
    return reproduction, args


def smoke_dataset():
    destination = OUTPUT / "smoke_data"
    destination.mkdir(exist_ok=True)
    for name in ("data.yaml", "train.txt", "val.txt"):
        shutil.copyfile(BASELINE / "smoke_data" / name, destination / name)
    return destination / "data.yaml"


def train(phase):
    started = perf_counter()
    short = phase == "smoke"
    if not load_json(OUTPUT / "technical_checks.json")["passed"]:
        raise RuntimeError("Teknik doğrulamalar başarılı olmadan eğitim başlatılamaz.")
    if not short:
        receipt = load_json(OUTPUT / "smoke" / "training_receipt.json")
        if not (receipt["inference_verified"] and receipt["initial_sha256"] == sha256(INITIAL)
                and receipt["actual_batch_sizes"] == [8]):
            raise RuntimeError("Kısa CUDA denemesi geçerli değil.")
    reproduction, baseline_args = experiment_inputs()
    options = {k: v for k, v in baseline_args.items() if k not in {"model", "save_dir", "mode", "project", "name", "data"}}
    options.update(project=str(OUTPUT), name=phase, data=str(DATA / "data.yaml"))
    if short:
        options.update(epochs=1, plots=False, data=str(smoke_dataset()))
    run = OUTPUT / phase
    if run.exists():
        raise FileExistsError(f"Mevcut çalışma korunuyor: {run}")
    records = load_json(DATA / "annotations.json")
    mean, weights = normalized_annotations(records)
    matcher = TargetWeights(DATA, weights)
    if short:
        write_json(OUTPUT / "weights.json", {"train_positive_mean": mean, "records": weights})
        write_csv(OUTPUT / "weights.csv", weights, list(weights[0]))
        write_json(OUTPUT / "reproduction.json", {
            "reference": reproduction, "baseline_args": baseline_args,
            "baseline_args_sha256": sha256(BASELINE / "main" / "args.yaml"),
            "weights_sha256": sha256(OUTPUT / "weights.json"),
            "custom_loss": "weighted positive BCE/CIoU/L1; unchanged TAL and E2E schedule",
            "evaluation_loss": "standard unweighted EMA loss",
        })
    else:
        saved = load_json(OUTPUT / "weights.json")
        assert mean == saved["train_positive_mean"]
        assert weights == saved["records"]

    model = YOLO(str(INITIAL))
    torch.cuda.reset_peak_memory_stats(0)
    train_started = perf_counter()
    audits = []
    finite_batches = []

    def epoch_end(trainer):
        assert trainer.batch_size == 8
        criterion = trainer.model.criterion
        record = {
            "epoch": trainer.epoch + 1, "fitness": float(trainer.fitness),
            "best_written": trainer.fitness == trainer.best_fitness,
            "elapsed_seconds": perf_counter() - train_started, "batch": trainer.batch_size,
            "allocated_mib": torch.cuda.max_memory_allocated(0) / 2**20,
            "reserved_mib": torch.cuda.max_memory_reserved(0) / 2**20,
            "o2m_next": criterion.o2m, "o2o_next": criterion.o2o,
            "optimizer": type(trainer.optimizer).__name__,
            "standard_validation_loss": type(trainer.ema.ema.criterion).__name__ == "E2ELoss"
                and type(trainer.ema.ema.criterion.one2one).__name__ == "v8DetectionLoss",
        }
        if record["optimizer"] != "AdamW" or not record["standard_validation_loss"]:
            raise RuntimeError("Optimizatör veya doğrulama kaybı standart koşullarla uyuşmuyor.")
        audits.append(record)
        with (run / "epoch_audit.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(f"AUDIT {record['epoch']}/{options['epochs']} mAP {record['fitness']:.5f} "
              f"peak {record['reserved_mib']:.0f} MiB time {record['elapsed_seconds']:.1f}s", flush=True)

    def batch_end(trainer):
        loss = trainer.loss.detach()
        if not torch.isfinite(loss).all():
            raise FloatingPointError("GPU denemesinde sonlu olmayan kayıp.")
        finite_batches.append(float(loss.max()))

    model.add_callback("on_model_save", epoch_end)
    if short:
        model.add_callback("on_train_batch_end", batch_end)
    model.train(trainer=partial(StructuralTrainer, target_weights=matcher), **options)
    rows = loss_rows(run)
    assert len(rows) == len(audits) == options["epochs"]
    assert [row["epoch"] for row in audits] == list(range(1, options["epochs"] + 1))
    best = [row for row in audits if row["best_written"]][-1]
    weights_dir = run / "weights"
    result = {
        "phase": phase, "seconds": perf_counter() - train_started, "wall_seconds": perf_counter() - started,
        "epochs": len(rows), "best_epoch": best["epoch"], "best_fitness": best["fitness"],
        "initial_sha256": sha256(INITIAL), "best_sha256": sha256(weights_dir / "best.pt"),
        "last_sha256": sha256(weights_dir / "last.pt"), "actual_batch_sizes": [8], "precision": "bf16",
        "peak_allocated_mib": max(row["allocated_mib"] for row in audits),
        "peak_reserved_mib": max(row["reserved_mib"] for row in audits),
        "validation_loss": "standard", "optimizer": best["optimizer"],
    }
    if short:
        loaded = YOLO(str(weights_dir / "best.pt"))
        image = next(row["goruntu"] for row in records if row["bolum"] == "val")
        prediction = loaded.predict(str(DATA / image), device=0, imgsz=512, conf=.001, verbose=False)[0]
        assert type(loaded.model).__name__ == "DetectionModel"
        assert prediction.orig_shape == (512, 512) and torch.isfinite(prediction.boxes.data).all()
        result.update(inference_verified=True, prediction_shape=list(prediction.boxes.data.shape),
                      finite_train_batches=len(finite_batches), max_batch_loss=max(finite_batches),
                      losses=rows[-1])
    write_json(run / "training_receipt.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "main"))
    arguments = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 kullanılamıyor.")
    train(arguments.phase)
