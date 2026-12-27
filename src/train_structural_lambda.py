"""Yapısal YOLO26n için ayrı, devam edilebilir lambda deneyleri."""

import argparse
import csv
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from ultralytics import YOLO
from ultralytics.utils import YAML

from generate_gaps import write_csv, write_json
from structural_yolo_loss import StructuralTrainer, TargetWeights, normalized_annotations
from train_baseline_yolo26 import DATA, INITIAL, OUTPUT as BASELINE, load_json, sha256
from train_structural_yolo import OUTPUT as LEGACY, experiment_inputs


OUTPUT = BASELINE.parent / "structural_yolo26_lambda"
LAMBDAS = (2, 4, 8)
RUN_KEYS = {"model", "data", "save_dir", "project", "name", "resume", "mode"}
# Kaydedilen checkpoint, kurulum sırasında çözümlenmiş değerleri içerir.
RESOLVED = {"optimizer": "AdamW", "lr0": .002, "warmup_bias_lr": 0., "max_det": 300,
            "augmentations": None}


def experiment_options(reference_args, run, checkpoint=None):
    options = {key: value for key, value in reference_args.items() if key not in RUN_KEYS}
    options.update(data=str(DATA / "data.yaml"), project=str(run.parent), name=run.name,
                   resume=str(checkpoint) if checkpoint else False)
    if checkpoint:
        options["save_dir"] = str(run)
    return options


def validate_checkpoint(checkpoint, run, options):
    epoch = checkpoint.get("epoch", -1)
    if not isinstance(epoch, int) or not 0 <= epoch < options["epochs"] - 1:
        raise ValueError("Checkpoint tamamlanmamış bir epoch çalışmasına ait olmalı.")
    if not checkpoint.get("optimizer") or checkpoint.get("ema") is None:
        raise ValueError("Devam için optimizer ve EMA durumu olan last.pt gerekir.")
    saved = checkpoint.get("train_args", {})
    for key, expected in (
        ("save_dir", run), ("data", Path(options["data"])),
    ):
        if not saved.get(key) or Path(saved[key]).resolve() != expected.resolve():
            raise ValueError(f"Checkpoint bu deneyle uyuşmuyor: {key}")
    for key, expected in options.items():
        if key not in RUN_KEYS and saved.get(key) not in (expected, RESOLVED.get(key, expected)):
            raise ValueError(f"Checkpoint eğitim ayarı farklı: {key}")
    for key, expected in (("optimizer", "AdamW"), ("lr0", .002), ("warmup_bias_lr", 0.)):
        if saved.get(key) != expected:
            raise ValueError(f"Checkpoint'in çözümlenmiş optimizasyon ayarı yanlış: {key}")
    completed = epoch + 1
    results = checkpoint.get("train_results", {})
    if results.get("epoch") != list(range(1, completed + 1)) or any(
        len(values) != completed for values in results.values()
    ):
        raise ValueError("Checkpoint'teki epoch geçmişi eksik veya tutarsız.")
    return completed


def restore_committed_files(checkpoint, run, last):
    # Oturum yazma sırasında kesildiyse CSV, son tamamlanmış checkpoint'ten ileride olabilir.
    results = checkpoint["train_results"]
    csv_path = run / "results.csv"
    with TemporaryDirectory(prefix="restore-", dir=run) as directory:
        temporary = Path(directory) / "results.csv"
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(results)
            writer.writerows(zip(*results.values(), strict=True))
        temporary.replace(csv_path)
        # Son checkpoint yeni en iyi ağırlıksa ve taşıma yarıda kaldıysa best.pt türetilebilir.
        if (checkpoint["train_metrics"]["fitness"] == checkpoint["best_fitness"]
                and last.is_file()):
            best = last.with_name("best.pt")
            temporary = Path(directory) / "best.pt"
            shutil.copyfile(last, temporary)
            temporary.replace(best)


class ComparableCheckpointMixin:
    """Checkpoint'leri tamamlandıktan sonra tek dosya değişimiyle yayınlar."""

    def preprocess_batch(self, batch):
        if self.batch_size != 8:
            raise RuntimeError("Karşılaştırılabilir deney için batch 8 korunmalı.")
        return super().preprocess_batch(batch)

    def save_model(self):
        last, best = self.last, self.best
        with TemporaryDirectory(prefix="checkpoint-", dir=self.wdir) as directory:
            temporary = Path(directory)
            self.last, self.best = temporary / "last.pt", temporary / "best.pt"
            try:
                saved = super().save_model()
                if saved:
                    self.last.replace(last)
                    if self.best.is_file():
                        self.best.replace(best)
                return saved
            finally:
                self.last, self.best = last, best


class LambdaTrainer(ComparableCheckpointMixin, StructuralTrainer):
    """Yapısal eğitimde karşılaştırılabilir batch ve güvenli checkpoint kullanır."""


def prepare(lambda_value, run):
    reproduction, baseline_args = experiment_inputs()
    previous_args = YAML.load(LEGACY / "main" / "args.yaml")
    for key, value in baseline_args.items():
        if key not in RUN_KEYS and previous_args[key] != value:
            raise ValueError(f"Standart ve önceki yapısal deney ayarları farklı: {key}")
    mean, weights = normalized_annotations(load_json(DATA / "annotations.json"), lambda_value)
    matcher = TargetWeights(DATA, weights)
    options = experiment_options(previous_args, run)
    specification = {
        "lambda": lambda_value, "initial_sha256": reproduction["initial_sha256"],
        "data_split_sha256": reproduction["data"]["ayrim_sha256"],
        "data_annotations_sha256": reproduction["data"]["etiket_manifest_sha256"],
        "ultralytics": reproduction["ultralytics"], "train_positive_mean": mean,
        "options": options,
    }
    return specification, weights, matcher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lambda", dest="lambda_value", type=int, choices=LAMBDAS, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--start", action="store_true", help="Yeni eğitim başlat.")
    action.add_argument("--resume", action="store_true", help="Aynı deneyin last.pt dosyasından devam et.")
    args = parser.parse_args()
    run = OUTPUT / f"lambda_{args.lambda_value}"
    specification, weights, matcher = prepare(args.lambda_value, run)
    if not (args.start or args.resume):
        print(f"Hazır · lambda={args.lambda_value} · {len(weights)} kayıt · "
              f"eğitim pozitif ortalaması {specification['train_positive_mean']:.6f} · {run}")
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Önceki deneylerin CUDA BF16 koşulu sağlanmıyor.")
    from functools import partial

    specification_path = run / "experiment.json"
    weights_path = run / "weights.json"
    last = run / "weights" / "last.pt"
    options = specification["options"]
    if args.resume:
        if load_json(specification_path) != specification or load_json(weights_path) != weights:
            raise ValueError("Devam için lambda, ayarlar, veri ve ağırlık kayıtları aynı olmalı.")
        if not last.is_file():
            raise FileNotFoundError(last)
        model = YOLO(str(last))
        validate_checkpoint(model.ckpt, run, options)
        restore_committed_files(model.ckpt, run, last)
        options = {**options, "resume": str(last), "save_dir": str(run)}
    else:
        run.mkdir(parents=True, exist_ok=False)
        write_json(specification_path, specification)
        write_json(weights_path, weights)
        write_csv(run / "weights.csv", weights, list(weights[0]))
        model = YOLO(str(INITIAL))
    model.train(trainer=partial(LambdaTrainer, target_weights=matcher), **options)


if __name__ == "__main__":
    main()
