"""Lambda ayarını ve devam sözleşmesini eğitim başlatmadan sınar."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from ultralytics.utils.loss import E2ELoss

from structural_yolo_loss import StructuralDetectionLoss, StructuralTrainer, normalized_annotations
from train_structural_lambda import (
    DATA, LEGACY, LambdaTrainer, experiment_options, restore_committed_files, validate_checkpoint,
)


class LambdaWeightsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = json.loads((DATA / "annotations.json").read_text(encoding="utf-8"))

    def test_lambda_two_matches_every_saved_weight_exactly(self):
        archived = json.loads((LEGACY / "weights.json").read_text(encoding="utf-8"))
        mean, rows = normalized_annotations(self.rows, 2)
        self.assertEqual(mean, archived["train_positive_mean"])
        self.assertEqual(rows, archived["records"])
        self.assertEqual((mean, rows), normalized_annotations(self.rows))

    def test_lambda_four_and_eight_change_only_positive_training_weights(self):
        for value in (4, 8):
            with self.subTest(lambda_value=value):
                mean, rows = normalized_annotations(self.rows, value)
                train = [row for row in rows if row["bolum"] == "train" and row["nesne_indeksi"] == 0]
                self.assertEqual(len(train), 2880)
                self.assertAlmostEqual(sum(row["egitim_w"] for row in train) / len(train), 1)
                for row in rows:
                    if row["nesne_indeksi"] is None:
                        self.assertEqual((row["ham_w"], row["egitim_w"]), (1, 1))
                    else:
                        self.assertEqual(row["ham_w"], 1 + value * row["S"])
                        expected = row["ham_w"] / mean if row["bolum"] == "train" else 1
                        self.assertEqual(row["egitim_w"], expected)

    def test_invalid_lambda_is_rejected(self):
        for value in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                normalized_annotations(self.rows, value)


class ResumeTests(unittest.TestCase):
    def test_run_options_copy_training_conditions(self):
        common = {"epochs": 50, "imgsz": 512, "batch": 8, "device": "0", "amp": "bf16",
                  "seed": 42, "optimizer": "auto", "fliplr": .5, "mosaic": 0}
        target = Path("runs/structural_yolo26_lambda/lambda_4")
        fresh = experiment_options(common, target)
        resumed = experiment_options(common, target, target / "weights/last.pt")
        self.assertTrue(all(fresh[key] == resumed[key] == value for key, value in common.items()))
        self.assertFalse(fresh["resume"])
        self.assertEqual(resumed["save_dir"], str(target))
        self.assertNotEqual(fresh["name"], experiment_options(common, target.with_name("lambda_8"))["name"])

    def test_resume_validates_ownership_and_restores_committed_history(self):
        with TemporaryDirectory() as directory:
            run = Path(directory) / "lambda_4"
            last = run / "weights" / "last.pt"
            last.parent.mkdir(parents=True)
            last.write_bytes(b"committed checkpoint fixture")
            (run / "results.csv").write_text("epoch,time\n1,5\n2,10\n3,15\n", encoding="utf-8")
            options = experiment_options({"batch": 8, "epochs": 50, "amp": "bf16"}, run)
            checkpoint = {
                "epoch": 1, "optimizer": {"state": {}, "param_groups": []}, "ema": object(),
                "train_args": {**options, "save_dir": str(run), "optimizer": "AdamW",
                               "lr0": .002, "warmup_bias_lr": 0.},
                "train_results": {"epoch": [1, 2], "time": [5, 10]},
                "train_metrics": {"fitness": .8}, "best_fitness": .8,
            }
            self.assertEqual(validate_checkpoint(checkpoint, run, options), 2)
            restore_committed_files(checkpoint, run, last)
            with (run / "results.csv").open(encoding="utf-8", newline="") as stream:
                self.assertEqual([row["epoch"] for row in csv.DictReader(stream)], ["1", "2"])
            self.assertEqual(last.with_name("best.pt").read_bytes(), last.read_bytes())
            with self.assertRaisesRegex(ValueError, "save_dir"):
                validate_checkpoint(checkpoint, run.with_name("lambda_8"), options)
            with self.assertRaisesRegex(ValueError, "tamamlanmamış"):
                validate_checkpoint({**checkpoint, "epoch": 49}, run, options)
            with self.assertRaisesRegex(ValueError, "optimizer"):
                validate_checkpoint({**checkpoint, "optimizer": None}, run, options)

    def test_native_resume_schedule_is_transferred_to_weighted_heads(self):
        model = torch.nn.Module()
        head = torch.nn.Linear(1, 1)
        head.reg_max, head.nc, head.one2one_cv2 = 1, 1, True
        head.stride = torch.tensor([8, 16, 32])
        model.model = torch.nn.ModuleList([head])
        model.args = SimpleNamespace(epochs=50)
        model.init_criterion = lambda: E2ELoss(model)
        trainer = object.__new__(StructuralTrainer)
        trainer.args = SimpleNamespace(model="checkpoint-fixture")
        trainer.model = model
        trainer.resume = True
        trainer.epochs = 50
        trainer._load_checkpoint_state = Mock()
        checkpoint = {"epoch": 11}
        trainer.resume_training(checkpoint)
        trainer._load_checkpoint_state.assert_called_once_with(checkpoint)
        self.assertEqual(trainer.start_epoch, 12)
        self.assertIsInstance(model.criterion.one2many, StructuralDetectionLoss)
        self.assertIsInstance(model.criterion.one2one, StructuralDetectionLoss)
        self.assertEqual(model.criterion.updates, 12)
        standard = model.init_criterion()
        for _ in range(12):
            standard.update()
        self.assertEqual((model.criterion.o2m, model.criterion.o2o), (standard.o2m, standard.o2o))

    def test_interrupted_checkpoint_write_leaves_published_last_intact(self):
        with TemporaryDirectory() as directory:
            trainer = object.__new__(LambdaTrainer)
            trainer.wdir = Path(directory)
            trainer.last = trainer.wdir / "last.pt"
            trainer.best = trainer.wdir / "best.pt"
            trainer.last.write_bytes(b"old")

            def partial_write(instance):
                instance.last.write_bytes(b"partial")
                raise OSError("simulated interruption")

            with patch.object(StructuralTrainer, "save_model", partial_write):
                with self.assertRaises(OSError):
                    trainer.save_model()
            self.assertEqual(trainer.last.read_bytes(), b"old")

            def complete_write(instance):
                instance.last.write_bytes(b"new")
                instance.best.write_bytes(b"new")
                return True

            with patch.object(StructuralTrainer, "save_model", complete_write):
                self.assertTrue(trainer.save_model())
            self.assertEqual(trainer.last.read_bytes(), b"new")
            self.assertEqual(trainer.best.read_bytes(), b"new")


if __name__ == "__main__":
    unittest.main()
