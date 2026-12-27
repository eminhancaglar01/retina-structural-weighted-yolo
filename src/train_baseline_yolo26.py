"""Doğrulanmış FIVES kopukluk verisinde standart YOLO26n eğitimi."""

import argparse
import csv
import json
import math
import platform
from importlib.metadata import distributions
from time import perf_counter

import numpy as np
import torch
from ultralytics import YOLO, __version__

from generate_gaps import write_json
from inspect_dataset import PROJECT_ROOT
from prepare_yolo_gap_full import OUTPUT as DATA
from prepare_yolo_gap_pilot import sha256


OUTPUT = PROJECT_ROOT / "runs" / "baseline_yolo26"
INITIAL = OUTPUT / "initial" / "yolo26n.pt"
INITIAL_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"
AUGMENTATION = {
    "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0, "bgr": 0.0,
    "mosaic": 0.0, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "close_mosaic": 0,
    "degrees": 0.0, "translate": 0.0, "scale": 0.0, "shear": 0.0, "perspective": 0.0,
    "flipud": 0.0, "fliplr": 0.5, "multi_scale": 0.0, "augmentations": [],
}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def loss_rows(run):
    with (run / "results.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [{key.strip(): float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    if not rows or not all(math.isfinite(v) for row in rows for k, v in row.items() if "loss" in k):
        raise ValueError(f"Eğitim veya doğrulama kaybı eksik/sonlu değil: {run}")
    return rows


def smoke_data(records):
    folder = OUTPUT / "smoke_data"
    folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    for subset, count in (("train", 128), ("val", 64)):
        paths = sorted(row["goruntu"] for row in records if row["bolum"] == subset)
        picks = rng.choice(paths, count, replace=False)
        (folder / f"{subset}.txt").write_text(
            "".join((DATA / name).as_posix() + "\n" for name in picks), encoding="utf-8",
        )
    yaml = folder / "data.yaml"
    yaml.write_text("train: train.txt\nval: val.txt\nchannels: 3\nnames:\n  0: gap\n", encoding="utf-8")
    return yaml


def train_once(mode, batch, records, name=None):
    full = mode == "train"
    name = name or ("main" if full else f"smoke_batch{batch}")
    run = OUTPUT / name
    if run.exists():
        raise FileExistsError(f"Mevcut eğitim klasörü korunuyor: {run}")
    dataset = DATA / "data.yaml" if full else smoke_data(records)
    options = {
        "data": str(dataset), "epochs": 50 if full else 1, "imgsz": 512, "device": 0,
        "batch": batch, "seed": 42, "deterministic": True, "workers": 2,
        "amp": "bf16", "patience": 0, "save": True, "val": True, "plots": full,
        "resume": False, "cache": False, "project": str(OUTPUT), "name": name, **AUGMENTATION,
    }
    model = YOLO(str(INITIAL))
    if model.task != "detect" or len(model.names) != 80:
        raise ValueError("Başlangıç dosyası 80 sınıflı COCO tespit ağırlığı olmalı.")
    torch.cuda.reset_peak_memory_stats(0)
    begin = perf_counter()
    smoke_losses = []

    def record_epoch(trainer):
        elapsed = perf_counter() - begin
        status = {
            "epoch": trainer.epoch + 1, "fitness": float(trainer.fitness),
            "best_fitness": float(trainer.best_fitness), "best_written": trainer.fitness == trainer.best_fitness,
            "batch": trainer.batch_size, "elapsed_seconds": elapsed,
            "peak_allocated_mib": torch.cuda.max_memory_allocated(0) / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(0) / 2**20,
            "metrics": {key: float(val) for key, val in trainer.metrics.items()},
        }
        free, total = torch.cuda.mem_get_info(0)
        status["device_used_mib_at_epoch_end"] = (total - free) / 2**20
        with (run / "epoch_audit.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(status, allow_nan=False) + "\n")
        print(f"AUDIT epoch {status['epoch']}/{options['epochs']} · "
              f"mAP50-95 {status['fitness']:.5f} · {elapsed:.1f}s · "
              f"peak reserved {status['peak_reserved_mib']:.0f} MiB", flush=True)

    def record_smoke_loss(trainer):
        loss = trainer.loss.detach()
        if not torch.isfinite(loss).all():
            raise FloatingPointError("Kısa denemede sonlu olmayan eğitim kaybı.")
        smoke_losses.append(float(loss.max()))

    model.add_callback("on_model_save", record_epoch)
    if not full:
        model.add_callback("on_train_batch_end", record_smoke_loss)
    model.train(**options)
    rows = loss_rows(run)
    audits = [json.loads(line) for line in (run / "epoch_audit.jsonl").read_text().splitlines()]
    assert len(rows) == len(audits) == options["epochs"]
    assert [r["epoch"] for r in audits] == list(range(1, options["epochs"] + 1))
    best = [r for r in audits if r["best_written"]][-1]
    assert all((run / "weights" / file).is_file() for file in ("best.pt", "last.pt"))
    receipt = {
        "initial_sha256": sha256(INITIAL), "initial_url": INITIAL_URL,
        "batch_requested": batch, "batch_actual": sorted({r["batch"] for r in audits}),
        "precision": options["amp"], "seconds": perf_counter() - begin,
        "best_epoch": best["epoch"], "best_fitness": best["fitness"],
        "peak_allocated_mib": max(r["peak_allocated_mib"] for r in audits),
        "peak_reserved_mib": max(r["peak_reserved_mib"] for r in audits),
        "device_used_epoch_end_max_mib": max(r["device_used_mib_at_epoch_end"] for r in audits),
        "gpu": torch.cuda.get_device_name(0),
    }
    if not full:
        weights = YOLO(str(run / "weights" / "best.pt"))
        image = next(row["goruntu"] for row in records if row["bolum"] == "val")
        prediction = weights.predict(str(DATA / image), device=0, imgsz=512, conf=.001, verbose=False)[0]
        assert prediction.orig_shape == (512, 512) and torch.isfinite(prediction.boxes.data).all()
        receipt.update({
            "finite_train_batches": len(smoke_losses), "max_train_batch_loss": max(smoke_losses),
            "train_images_per_second_epoch": 128 / audits[-1]["elapsed_seconds"],
            "prediction_shape": list(prediction.boxes.data.shape), "loss_and_metrics": rows[-1],
        })
    write_json(run / "training_receipt.json", receipt)
    return receipt, name


def prepare_manifest():
    report = load_json(DATA / "full_report.json")
    assert sha256(DATA / "annotations.json") == report["etiket_manifest_sha256"]
    assert sha256(DATA / "source_split.json") == report["ayrim_sha256"]
    write_json(OUTPUT / "reproduction.json", {
        "initial_file": str(INITIAL.relative_to(OUTPUT)), "initial_sha256": sha256(INITIAL),
        "initial_url": INITIAL_URL, "pytorch": torch.__version__, "cuda": torch.version.cuda,
        "ultralytics": __version__, "gpu": torch.cuda.get_device_name(0), "python": platform.python_version(),
        "packages": {p.metadata["Name"]: p.version for p in distributions() if p.metadata["Name"]},
        "data": report, "data_yaml_sha256": sha256(DATA / "data.yaml"),
        "standard_loss": True, "structural_weights_used": False, "augmentation": AUGMENTATION,
    })


def smoke(records):
    prepare_manifest()
    errors = []
    for batch in (8, 4, 2, 1):
        try:
            receipt, name = train_once("smoke", batch, records)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            errors.append({"batch": batch, "error": str(exc)})
        else:
            receipt.update({"run": name, "oom_attempts": errors})
            write_json(OUTPUT / "smoke_receipt.json", receipt)
            return
        torch.cuda.empty_cache()
    raise RuntimeError(f"Kısa eğitim GPU belleğine sığmadı: {errors}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "train"))
    parser.add_argument("--batch", type=int)
    parser.add_argument("--name")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA veya BF16 kullanılamıyor.")
    records = load_json(DATA / "annotations.json")
    if args.phase == "smoke":
        smoke(records)
    else:
        receipt = load_json(OUTPUT / "smoke_receipt.json")
        assert receipt["initial_sha256"] == sha256(INITIAL) and receipt["finite_train_batches"] > 0
        batch = args.batch or min(receipt["batch_actual"])
        train_once("train", batch, records, args.name)


if __name__ == "__main__":
    main()
