"""Standart ve λ=8 YOLO26n için seed 43/44 tekrarlarını hazırlar."""

import argparse
from functools import partial

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import YAML

from evaluate_lambda_optimization import MODEL_RUNS
from generate_gaps import write_csv, write_json
from structural_yolo_loss import TargetWeights, normalized_annotations
from train_baseline_yolo26 import DATA, INITIAL, OUTPUT as BASELINE, load_json
from train_structural_lambda import (
    RUN_KEYS, ComparableCheckpointMixin, LambdaTrainer, experiment_options,
    restore_committed_files, validate_checkpoint,
)
from train_structural_yolo import experiment_inputs


OUTPUT = BASELINE.parent / "repeat_experiments"
SEEDS = (43, 44)
MODELS = {"standart": "Standart", "lambda_8": "λ=8"}


class RepeatStandardTrainer(ComparableCheckpointMixin, DetectionTrainer):
    """Standart kayıp ile aynı batch ve checkpoint politikasını kullanır."""


def run_path(model, seed):
    return OUTPUT / model / f"seed_{seed}"


def training_plan(model, seed, baseline_args, reproduction):
    if model not in MODELS or seed not in SEEDS:
        raise ValueError("Yalnız standart/λ=8 ve seed 43/44 tekrarları tanımlı.")
    historical, _ = MODEL_RUNS[MODELS[model]]
    archive_args = YAML.load(historical / "args.yaml")
    if any(archive_args.get(key) != value for key, value in baseline_args.items() if key not in RUN_KEYS):
        raise ValueError("Arşivlenmiş seed 42 eğitim koşulları farklı.")
    run = run_path(model, seed)
    options = experiment_options(archive_args, run)
    # Manifest yazıldıktan sonra Ultralytics'in dizine otomatik sonek eklemesini engelle.
    options.update(seed=seed, save_dir=str(run))
    return {
        "model": model, "seed": seed, "lambda": 0 if model == "standart" else 8,
        "initial_sha256": reproduction["initial_sha256"],
        "data_split_sha256": reproduction["data"]["ayrim_sha256"],
        "data_annotations_sha256": reproduction["data"]["etiket_manifest_sha256"],
        "data_yaml_sha256": reproduction["data_yaml_sha256"],
        "ultralytics": reproduction["ultralytics"], "options": options,
    }


def prepare_weights(plan):
    if plan["model"] == "standart":
        return None, RepeatStandardTrainer
    mean, records = normalized_annotations(load_json(DATA / "annotations.json"), 8)
    historical_manifest = MODEL_RUNS["λ=8"][1]
    if load_json(historical_manifest / "weights.json") != records:
        raise ValueError("λ=8 ağırlıkları seed 42 deneyinden farklı.")
    if load_json(historical_manifest / "experiment.json")["train_positive_mean"] != mean:
        raise ValueError("λ=8 eğitim pozitiflerinin normalizasyonu farklı.")
    return records, partial(LambdaTrainer, target_weights=TargetWeights(DATA, records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--seed", choices=SEEDS, type=int, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--start", action="store_true", help="Yeni eğitim başlat.")
    action.add_argument("--resume", action="store_true", help="Aynı koşunun last.pt dosyasından devam et.")
    args = parser.parse_args()
    reproduction, baseline_args = experiment_inputs()
    plan = training_plan(args.model, args.seed, baseline_args, reproduction)
    options = plan["options"]
    run = run_path(args.model, args.seed)
    weights, trainer = prepare_weights(plan)
    if not (args.start or args.resume):
        print(f"Hazır · {args.model} · seed {args.seed} · 50 epoch · {run}")
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Arşivlenmiş deney koşulları için CUDA BF16 gerekiyor.")
    if args.resume:
        if load_json(run / "experiment.json") != plan:
            raise ValueError("Devam edilecek koşunun model, seed, veri veya ayar kaydı farklı.")
        if weights is not None and load_json(run / "weights.json") != weights:
            raise ValueError("Devam edilecek koşunun λ=8 ağırlıkları farklı.")
        last = run / "weights" / "last.pt"
        if not last.is_file():
            raise FileNotFoundError(last)
        model = YOLO(str(last))
        validate_checkpoint(model.ckpt, run, options)
        restore_committed_files(model.ckpt, run, last)
        options = {**options, "resume": str(last)}
    else:
        run.mkdir(parents=True, exist_ok=False)
        write_json(run / "experiment.json", plan)
        if weights is not None:
            write_json(run / "weights.json", weights)
            write_csv(run / "weights.csv", weights, list(weights[0]))
        model = YOLO(str(INITIAL))
    model.train(trainer=trainer, **options)


if __name__ == "__main__":
    main()
