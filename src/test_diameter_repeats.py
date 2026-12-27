"""Çap tekrarlarının plan, geçmiş kayıt ve seed eşleştirme testleri."""

from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from evaluate_diameter_repeats import (
    ALL_SEEDS, METRICS, MODELS, archived_standard_and_lambda, read_archived, summarize,
)
from evaluate_diameter_yolo import validation_data
from evaluate_lambda_optimization import provenance
from train_baseline_yolo26 import OUTPUT as BASELINE, loss_rows
from train_diameter_repeats import SEEDS, check_manifest, preparation_path, repeat_path, repeat_plan, run_repeat
from train_diameter_yolo import OUTPUT, VARIANTS, plan_experiment, training_path
from train_structural_yolo import experiment_inputs


def fixture():
    values = (0.,1.,2.,4.)
    return [{"model":model,"seed":seed,**{m:(seed-42)+values[i]*(1+seed-42) for m in METRICS}}
            for i,model in enumerate(MODELS) for seed in ALL_SEEDS]


class DiameterRepeatTests(unittest.TestCase):
    def test_only_seed_and_output_routing_differ(self):
        excluded = {"seed","save_dir","project","name"}
        directories = set()
        for model in VARIANTS:
            original,original_weights = plan_experiment(model)
            for seed in SEEDS:
                new,weights = repeat_plan(model,seed)
                self.assertEqual({k:v for k,v in original.items() if k not in ("seed","options")},
                                 {k:v for k,v in new.items() if k not in ("seed","options")})
                self.assertEqual({k:v for k,v in original["options"].items() if k not in excluded},
                                 {k:v for k,v in new["options"].items() if k not in excluded})
                self.assertEqual((new["seed"],new["options"]["seed"]),(seed,seed))
                self.assertEqual(weights,original_weights)
                self.assertNotEqual(training_path(model),repeat_path(model,seed))
                directories.add(Path(new["options"]["save_dir"]))
                check_manifest(preparation_path(model,seed),model,new,weights)
        self.assertEqual(len(directories),4)

    def test_preparation_does_not_construct_a_model(self):
        with patch("train_diameter_repeats.YOLO") as yolo:
            run_repeat("diameter_only",43,"prepare")
            yolo.assert_not_called()

    def test_start_and_resume_forward_correct_paths(self):
        for action in ("start","resume"):
            with self.subTest(action=action), patch("train_diameter_repeats.repeat_plan") as plan, \
                    patch("train_diameter_repeats.TargetWeights"), patch("train_diameter_repeats.check_manifest"), \
                    patch("train_diameter_repeats.store_plan") as store, patch("train_diameter_repeats.YOLO") as yolo, \
                    patch("train_diameter_repeats.validate_checkpoint") as validate, \
                    patch("train_diameter_repeats.restore_committed_files") as restore, \
                    patch("train_diameter_repeats.torch.cuda.is_available",return_value=True), \
                    patch("train_diameter_repeats.torch.cuda.is_bf16_supported",return_value=True), \
                    patch.object(Path,"is_file",return_value=True):
                plan.return_value = {"options":{"seed":44,"resume":False}},[]
                yolo.return_value.ckpt = Mock()
                run_repeat("structural_diameter",44,action)
                kwargs = yolo.return_value.train.call_args.kwargs
                self.assertEqual(kwargs["seed"],44)
                if action=="resume":
                    last = repeat_path("structural_diameter",44)/"weights/last.pt"
                    self.assertEqual(kwargs["resume"],str(last))
                    validate.assert_called_once()
                    restore.assert_called_once()
                    store.assert_not_called()
                else:
                    self.assertFalse(kwargs["resume"])
                    store.assert_called_once()
                    validate.assert_not_called()
                    restore.assert_not_called()

    def test_real_archived_metrics_and_thin_denominator(self):
        positives = validation_data()
        rows = archived_standard_and_lambda(positives)
        self.assertEqual(len(rows),6)
        self.assertEqual({r["thin_n"] for r in rows},{258})
        reproduction,baseline = experiment_inputs()
        for model,thin_tp in (("diameter_only",252),("structural_diameter",251)):
            _,audit = provenance(training_path(model),baseline,loss_rows(BASELINE/"main"),
                                 reproduction["initial_sha256"],seed=42,allow_resume=True)
            result = read_archived(OUTPUT/"evaluation"/model/"seed_42",audit,positives,model,42)
            self.assertEqual(result["thin_tp"],thin_tp)

    def test_paired_means_sample_sd_and_interaction_units(self):
        summaries,pairs,factors = summarize(fixture()[::-1])
        self.assertEqual((len(summaries),len(pairs),len(factors)),(28,42,49))
        fp = next(r for r in factors if (r["kontrast"],r["olcut"])==("yapi_x_cap_etkilesimi","fp"))
        rate = next(r for r in factors if (r["kontrast"],r["olcut"])==("yapi_x_cap_etkilesimi","recall"))
        self.assertEqual([fp[f"seed_{s}"] for s in ALL_SEEDS],[1,2,3])
        self.assertEqual((fp["ortalama"],fp["ornek_ss"],fp["birim"]),(2,1,"kutu"))
        self.assertEqual((rate["ortalama"],rate["ornek_ss"],rate["birim"]),(200,100,"yüzde puan"))
        effect = next(r for r in factors if (r["kontrast"],r["olcut"])==("cap_ana_etki","fp"))
        self.assertEqual((effect["ortalama"],effect["ornek_ss"]),(5,2.5))

    def test_incomplete_or_duplicate_series_cannot_be_summarized(self):
        rows = fixture()
        for bad in (rows[:-1],rows[:-1]+rows[:1],rows+rows[:1]):
            with self.assertRaises(ValueError):
                summarize(bad)


if __name__=="__main__":
    unittest.main()
