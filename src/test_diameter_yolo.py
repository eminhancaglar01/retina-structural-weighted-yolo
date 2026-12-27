"""Damar ağırlıkları ve mevcut YOLO26n kayıp bileşenlerinin eğitim dışı testleri."""

from copy import copy, deepcopy
import unittest

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.loss import E2ELoss

from diameter_yolo_weights import diameter_annotations, diameter_factor, is_thin
from evaluate_diameter_yolo import thin_recall, validation_data
from evaluate_lambda_optimization import MODEL_RUNS
from structural_yolo_loss import TargetWeights, install_training_criterion, normalized_annotations
from test_structural_yolo_loss import prediction_fixture, targets
from train_baseline_yolo26 import DATA, INITIAL, load_json
from train_diameter_yolo import VARIANTS, plan_experiment


class DiameterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = load_json(DATA/"annotations.json")
        cls.plans = {variant:plan_experiment(variant) for variant in VARIANTS}

    def test_diameter_bounds_and_eval_band(self):
        for d,want in ((5,1),(7,1),(9.5,.5),(12,0),(30,0)):
            self.assertEqual(diameter_factor(d),want)
        for d in (None,float("nan"),float("inf"),0,-1,True):
            with self.assertRaises(ValueError):
                diameter_factor(d)
        self.assertTrue(is_thin(7))
        self.assertTrue(is_thin(11.999))
        self.assertFalse(is_thin(12))

    def test_formulas_manifest_mean_and_negatives(self):
        for variant,(plan,rows) in self.plans.items():
            train_w = []
            for row in rows:
                if row["nesne_indeksi"] is None:
                    self.assertEqual((row["D"],row["cap_piksel"],row["ham_w"],row["egitim_w"]),(None,None,1.,1.))
                else:
                    d = float(np.clip((12-row["cap_piksel"])/5,0,1))
                    expected = (1+VARIANTS[variant]*row["S"])*(1+d)
                    self.assertEqual((row["D"],row["ham_w"]),(d,expected))
                    if row["bolum"]=="train":
                        self.assertAlmostEqual(row["egitim_w"],expected/plan["train_positive_mean"],places=13)
                        train_w.append(row["egitim_w"])
                    else:
                        self.assertEqual(row["egitim_w"],1.)
            self.assertEqual(len(train_w),2880)
            self.assertAlmostEqual(float(np.mean(train_w)),1.,places=14)

    def test_val_does_not_enter_denominator(self):
        altered = deepcopy(self.records)
        for row in altered:
            if row["bolum"]=="val" and row["kutu_xyxy"] is not None:
                row["cap_piksel"] = 7.
        for variant,(plan,rows) in self.plans.items():
            mu,updated = diameter_annotations(altered,VARIANTS[variant])
            self.assertEqual(mu,plan["train_positive_mean"])
            self.assertEqual([r for r in rows if r["bolum"]=="train"],[r for r in updated if r["bolum"]=="train"])

    def test_lambda_eight_exact_archived_weights_without_diameter(self):
        mean,rows = diameter_annotations(self.records,8,use_diameter=False)
        legacy,reference = normalized_annotations(self.records,8)
        archived = load_json(MODEL_RUNS["λ=8"][1]/"weights.json")
        self.assertEqual(mean,legacy)
        self.assertEqual([{k:v for k,v in r.items() if k not in ("D","cap_piksel")} for r in rows],archived)
        self.assertEqual(archived,reference)

    def test_manifest_batch_binding_ignores_order_and_keeps_negative_one(self):
        for _,rows in self.plans.values():
            matcher = TargetWeights(DATA,rows)
            thin = next(r for r in rows if r["bolum"]=="train" and r["D"] and r["D"]>.8)
            wide = next(r for r in rows if r["bolum"]=="train" and r["D"]==0)
            negative = next(r for r in rows if r["bolum"]=="train" and r["nesne_indeksi"] is None)
            batch = [wide,negative,thin]
            actual = matcher.for_batch({"im_file":[str(DATA/r["goruntu"]) for r in batch],"batch_idx":torch.tensor([2,0])})
            torch.testing.assert_close(actual,torch.tensor([r["egitim_w"] for r in batch]),rtol=0,atol=0)

    def test_unit_case_matches_standard_and_lambda_eight_loss_and_gradients(self):
        model = YOLO(str(INITIAL)).model
        model.args = copy(DEFAULT_CFG)
        model.args.epochs = 50
        native = E2ELoss(model)
        reused = install_training_criterion(model)
        unit,uniform = diameter_annotations(self.records,0,use_diameter=False)
        self.assertEqual(unit,1.)
        self.assertTrue(all(r["egitim_w"]==1 for r in uniform))
        _,legacy = normalized_annotations(self.records,8)
        _,fallback = diameter_annotations(self.records,8,use_diameter=False)
        ordinary = [r["egitim_w"] for r in legacy if r["bolum"]=="train" and r["nesne_indeksi"]==0][:2]+[1.]
        fallback = [r["egitim_w"] for r in fallback if r["bolum"]=="train" and r["nesne_indeksi"]==0][:2]+[1.]
        preds = prediction_fixture("cpu")
        for reference_loss,trial_loss in (
            (native(preds,targets("cpu"))[0],reused(preds,targets("cpu",[1.,1.,1.]))[0]),
            (reused(preds,targets("cpu",ordinary))[0],reused(preds,targets("cpu",fallback))[0]),
        ):
            torch.testing.assert_close(reference_loss,trial_loss,rtol=0,atol=0)
            variables = [p[k] for p in preds.values() for k in ("boxes","scores")]
            for a,b in zip(torch.autograd.grad(reference_loss.sum(),variables,retain_graph=True),
                           torch.autograd.grad(trial_loss.sum(),variables,retain_graph=True),strict=True):
                torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_training_plans_and_validation_metric(self):
        a,b = (self.plans[k][0] for k in VARIANTS)
        self.assertNotEqual(a["options"]["save_dir"],b["options"]["save_dir"])
        for plan in (a,b):
            assert plan["evaluation"]["role"]=="geliştirme"
            self.assertEqual([plan["options"][k] for k in ("epochs","imgsz","batch","amp","seed")],[50,512,8,"bf16",42])
        pos = validation_data()
        matching = {key:is_thin(r["cap_piksel"]) for key,r in pos.items()}
        self.assertEqual(thin_recall(pos,matching),{"thin_n":258,"thin_tp":258,"thin_fn":0,"thin_recall":1.})


if __name__=="__main__":
    unittest.main()
