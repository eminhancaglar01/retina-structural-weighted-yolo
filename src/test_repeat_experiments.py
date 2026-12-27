"""Tekrar planını ve istatistikleri model eğitmeden sınar."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ultralytics.cfg import get_cfg, get_save_dir
from ultralytics.models.yolo.detect import DetectionTrainer

import evaluate_repeat_experiments as repeat_evaluation
from evaluate_repeat_experiments import ALL_SEEDS, METRICS, aggregate, get_seed_42
from train_baseline_yolo26 import OUTPUT as BASELINE, loss_rows
from train_repeat_experiments import MODELS, SEEDS, RepeatStandardTrainer, training_plan
from train_structural_lambda import ComparableCheckpointMixin, LambdaTrainer
from train_structural_yolo import experiment_inputs


class PreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reproduction, cls.baseline_args = experiment_inputs()

    def test_four_plans_preserve_settings_and_resolve_to_exact_folders(self):
        operational = {"model", "data", "save_dir", "project", "name", "resume", "mode", "seed"}
        with TemporaryDirectory() as directory, patch("train_repeat_experiments.OUTPUT", Path(directory)):
            folders = set()
            for model in MODELS:
                for seed in SEEDS:
                    plan = training_plan(model, seed, self.baseline_args, self.reproduction)
                    args = plan["options"]
                    self.assertEqual(args["seed"], seed)
                    self.assertEqual(args["data"], self.baseline_args["data"])
                    self.assertEqual(plan["initial_sha256"], self.reproduction["initial_sha256"])
                    self.assertEqual(plan["lambda"], 0 if model == "standart" else 8)
                    for key in self.baseline_args.keys() - operational:
                        self.assertEqual(args[key], self.baseline_args[key], key)
                    expected = Path(directory) / model / f"seed_{seed}"
                    expected.mkdir(parents=True)
                    self.assertEqual(get_save_dir(get_cfg(overrides=args)), expected.resolve())
                    folders.add(expected)
            self.assertEqual(len(folders), 4)

    def test_standard_and_structural_trainer_are_distinct_and_share_safe_saving(self):
        self.assertIs(RepeatStandardTrainer.resume_training, DetectionTrainer.resume_training)
        self.assertIsNot(LambdaTrainer.resume_training, DetectionTrainer.resume_training)
        self.assertIs(RepeatStandardTrainer.save_model, ComparableCheckpointMixin.save_model)
        self.assertIs(LambdaTrainer.save_model, ComparableCheckpointMixin.save_model)

    def test_archived_seed_42_rows_are_read_with_verified_checkpoint_hashes(self):
        rows = get_seed_42(self.reproduction, self.baseline_args, loss_rows(BASELINE / "main"))
        self.assertEqual({(r["model"], r["seed"]) for r in rows}, {("standart", 42), ("lambda_8", 42)})
        self.assertGreater(rows[1]["map50_95"], rows[0]["map50_95"])


class AggregationTests(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for model, values in (("standart", (.1, .2, .3)), ("lambda_8", (.3, .25, .35))):
            for seed, value in zip(ALL_SEEDS, values, strict=True):
                self.rows.append({"model": model, "seed": seed, **dict.fromkeys(METRICS, value)})

    def test_sample_std_and_paired_sign(self):
        means, differences, paired = aggregate(list(reversed(self.rows)))
        self.assertEqual((len(means), len(differences), len(paired)), (12, 18, 6))
        self.assertAlmostEqual(means[0]["mean"], .2)
        self.assertAlmostEqual(means[0]["sample_std"], .1)
        for row, expected in zip(differences[:3], (20, 5, 5), strict=True):
            self.assertAlmostEqual(row["difference_pp"], expected)
        self.assertAlmostEqual(paired[0]["mean_difference_pp"], 10)
        self.assertAlmostEqual(paired[0]["sample_std_pp"], 75**.5)

    def test_incomplete_or_duplicate_seed_cannot_produce_summary(self):
        with self.assertRaises(ValueError):
            aggregate(self.rows[:-1])
        with self.assertRaises(ValueError):
            aggregate(self.rows[:-1] + [self.rows[0]])

    def test_evaluate_cli_calls_real_signature_for_all_four_repeats(self):
        archived = [row for row in self.rows if row["seed"] == 42]
        positives = {"val.png": {"goruntu": "val.png", "bolum": "val", "kutu_xyxy": [0, 0, 1, 1]}}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runs = {(model, seed): root / model / str(seed) for model in MODELS for seed in SEEDS}
            for run in runs.values():
                (run / "weights").mkdir(parents=True)
                for file in ("experiment.json", "args.yaml", "results.csv", "weights/best.pt"):
                    (run / file).touch()

            def fixture(path):
                return list(positives.values()) if path.name == "annotations.json" else {}

            with (
                patch.object(sys, "argv", ["evaluate_repeat_experiments.py", "--evaluate"]),
                patch.object(repeat_evaluation, "OUTPUT", root),
                patch.object(repeat_evaluation, "run_path", side_effect=lambda model, seed: runs[model, seed]),
                patch.object(repeat_evaluation, "experiment_inputs", return_value=({"initial_sha256": "fixture"}, {})),
                patch.object(repeat_evaluation, "get_seed_42", return_value=archived.copy()),
                patch.object(repeat_evaluation, "load_json", side_effect=fixture),
                patch.object(repeat_evaluation, "training_plan", return_value={}),
                patch.object(repeat_evaluation, "loss_rows", return_value=[{}] * 50),
                patch.object(repeat_evaluation, "provenance", return_value=([], {})),
                patch.object(repeat_evaluation, "evaluate", autospec=True,
                             return_value=(dict.fromkeys(METRICS, .5), {})) as evaluate,
            ):
                repeat_evaluation.main()
                self.assertEqual(evaluate.call_count, 4)
                for (model, seed), run in runs.items():
                    evaluate.assert_any_call(run, f"{model}_seed_{seed}", positives, output=root / "evaluation")
                self.assertTrue((root / "evaluation" / "paired_summary.csv").is_file())


if __name__ == "__main__":
    unittest.main()
