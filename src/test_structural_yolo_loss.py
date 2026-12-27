"""Kurulu YOLO26 kaybına karşı sayısal, veri yolu ve CUDA testleri."""

import copy
import unittest

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils import DEFAULT_CFG, YAML
from ultralytics.utils.loss import E2ELoss

from generate_gaps import write_json
from structural_yolo_loss import (
    WEIGHT_KEY, StructuralDetectionLoss, TargetWeights, install_training_criterion, normalized_annotations,
)
from train_baseline_yolo26 import DATA, INITIAL, OUTPUT as BASELINE, load_json


def prediction_fixture(device):
    generator = torch.Generator().manual_seed(42)
    result = {}
    for branch in ("one2many", "one2one"):
        result[branch] = {
            "boxes": (1.6 + torch.rand((3, 4, 84), generator=generator) * .2).to(device).requires_grad_(),
            "scores": (torch.rand((3, 80, 84), generator=generator) * .6).to(device).requires_grad_(),
            "feats": [torch.empty((3, 1, n, n), device=device) for n in (8, 4, 2)],
        }
    return result


def targets(device, weights=None):
    batch = {
        "batch_idx": torch.tensor([0, 1], device=device),
        "cls": torch.zeros((2, 1), device=device),
        "bboxes": torch.tensor([[.375, .375, .40, .40], [.625, .625, .40, .40]], device=device),
    }
    if weights is not None:
        batch[WEIGHT_KEY] = torch.tensor(weights, device=device, dtype=torch.float32)
    return batch


class StructuralLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = YOLO(str(INITIAL)).model
        cls.model.args = copy.copy(DEFAULT_CFG)
        cls.model.args.epochs = 50
        cls.standard = E2ELoss(cls.model)
        cls.weighted = install_training_criterion(cls.model)

    def test_unit_weights_match_values_assignments_and_gradients_on_both_heads(self):
        for name in ("one2many", "one2one"):
            with self.subTest(head=name):
                preds = prediction_fixture("cpu")[name]
                baseline = getattr(self.standard, name)
                weighted = getattr(self.weighted, name)
                a, loss, _ = baseline.get_assigned_targets_and_loss(preds, targets("cpu"))
                b, modified, _ = weighted.get_assigned_targets_and_loss(preds, targets("cpu", [1, 1, 1]))
                self.assertTrue(a[0][0].any() and a[0][1].any())
                self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b, strict=True)))
                torch.testing.assert_close(loss, modified, rtol=0, atol=0)
                variables = (preds["boxes"], preds["scores"])
                for x, y in zip(torch.autograd.grad(loss.sum(), variables, retain_graph=True),
                                torch.autograd.grad(modified.sum(), variables), strict=True):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_positive_loss_and_gradients_change_without_background_effect(self):
        for name in ("one2many", "one2one"):
            with self.subTest(head=name):
                preds = prediction_fixture("cpu")[name]
                criterion = getattr(self.weighted, name)
                a, unit, _ = criterion.get_assigned_targets_and_loss(preds, targets("cpu", [1, 1, 1]))
                b, changed, _ = criterion.get_assigned_targets_and_loss(preds, targets("cpu", [2, 1, 9]))
                self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b, strict=True)))
                self.assertTrue(torch.all(changed > unit))
                self.assertEqual(int(a[0][2].sum()), 0)
                variables = (preds["boxes"], preds["scores"])
                old_box, old_cls = torch.autograd.grad(unit.sum(), variables, retain_graph=True)
                new_box, new_cls = torch.autograd.grad(changed.sum(), variables)
                torch.testing.assert_close(new_box[0], old_box[0] * 2, rtol=1e-6, atol=1e-9)
                self.assertGreater(torch.count_nonzero(new_box[0]).item(), 0)
                torch.testing.assert_close(new_box[1:], old_box[1:], rtol=0, atol=0)
                torch.testing.assert_close(new_cls[1:], old_cls[1:], rtol=0, atol=0)
                torch.testing.assert_close(new_cls[0, 1:], old_cls[0, 1:], rtol=0, atol=0)
                self.assertGreater(torch.count_nonzero(new_cls[0, 0] - old_cls[0, 0]).item(), 0)
                torch.testing.assert_close(new_cls[0, 0, ~a[0][0]], old_cls[0, 0, ~a[0][0]], rtol=0, atol=0)

    def test_head_mix_and_schedule_are_native(self):
        for _ in range(50):
            self.assertEqual(self.standard.o2m, self.weighted.o2m)
            self.assertEqual(self.standard.o2o, self.weighted.o2o)
            self.standard.update()
            self.weighted.update()
        self.assertIsInstance(self.weighted.one2one, StructuralDetectionLoss)
        self.assertIsInstance(self.weighted.one2many, StructuralDetectionLoss)

    def test_cuda_bf16_both_heads_are_finite_and_different(self):
        self.assertTrue(torch.cuda.is_bf16_supported())
        model = YOLO(str(INITIAL)).model.cuda()
        model.args = copy.copy(DEFAULT_CFG)
        native = E2ELoss(model)
        weighted = install_training_criterion(model)
        preds = prediction_fixture("cuda")
        for branch in preds.values():
            for key in ("boxes", "scores"):
                branch[key] = branch[key].detach().to(torch.bfloat16).requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            native_loss, _ = native(preds, targets("cuda"))
            same, _ = weighted(preds, targets("cuda", [1, 1, 1]))
            modified, _ = weighted(preds, targets("cuda", [1.6, .9, 1]))
        torch.testing.assert_close(same, native_loss, rtol=1e-6, atol=1e-7)
        self.assertTrue(torch.isfinite(modified).all())
        self.assertFalse(torch.equal(modified, native_loss))
        variables = [p[key] for p in preds.values() for key in ("boxes", "scores")]
        gradients = torch.autograd.grad(modified.sum(), variables)
        self.assertTrue(all(torch.isfinite(grad).all() and grad.abs().sum() > 0 for grad in gradients))

    def test_real_loader_flip_shuffle_and_negative_identity(self):
        args = copy.copy(DEFAULT_CFG)
        settings = YAML.load(BASELINE / "main" / "args.yaml")
        for key, value in settings.items():
            setattr(args, key, value)
        args.fliplr = 1.0
        data = YAML.load(DATA / "data.yaml")
        detector = YOLODataset(
            img_path=str(BASELINE / "smoke_data" / "train.txt"), data=data, task="detect",
            imgsz=512, augment=True, hyp=args, cache=False,
        )
        mean, rows = normalized_annotations(load_json(DATA / "annotations.json"))
        matcher = TargetWeights(DATA, rows)
        def label_count(label):
            return len(label["cls"])
        positives = [i for i, label in enumerate(detector.labels) if label_count(label)]
        negative = next(i for i, label in enumerate(detector.labels) if not label_count(label))
        a = detector[positives[0]]
        a_weight = matcher.for_batch(detector.collate_fn([a]))[0].item()
        b_index = next(i for i in positives if abs(
            matcher.for_batch(detector.collate_fn([detector[i]]))[0].item() - a_weight
        ) > 1e-4)
        b = detector[b_index]
        n = detector[negative]
        for item, index in ((a, positives[0]), (b, b_index)):
            expected = detector.labels[index]["bboxes"][0, 0]
            self.assertAlmostEqual(float(item["bboxes"][0, 0]), 1 - expected, places=5)
        # Ultralytics collate_fn, batch_idx tensörünü yerinde günceller.
        forward = matcher.for_batch(detector.collate_fn(copy.deepcopy([a, n, b])))
        reverse = matcher.for_batch(detector.collate_fn(copy.deepcopy([b, a, n])))
        torch.testing.assert_close(forward[[2, 0, 1]], reverse, rtol=0, atol=0)
        self.assertEqual(float(forward[1]), 1)
        self.assertNotEqual(float(forward[0]), float(forward[2]))
        self.assertAlmostEqual(np.mean([r["egitim_w"] for r in rows if r["bolum"] == "train"
                                        and r["nesne_indeksi"] is not None]), 1, places=12)
        self.assertTrue(all(r["egitim_w"] == 1 for r in rows if r["bolum"] == "val"))
        self.assertTrue(1 <= mean <= 3)

    def test_all_negative_batch_keeps_background_loss_and_gradient(self):
        empty = {"batch_idx": torch.empty(0), "cls": torch.empty((0, 1)),
                 "bboxes": torch.empty((0, 4)), WEIGHT_KEY: torch.tensor([5., 7., 9.])}
        preds = prediction_fixture("cpu")
        ordinary, _ = self.standard(preds, empty)
        weighted, _ = self.weighted(preds, empty)
        torch.testing.assert_close(ordinary, weighted, rtol=0, atol=0)
        variables = [p["scores"] for p in preds.values()]
        for native, custom in zip(torch.autograd.grad(ordinary.sum(), variables, retain_graph=True),
                                  torch.autograd.grad(weighted.sum(), variables), strict=True):
            torch.testing.assert_close(native, custom, rtol=0, atol=0)


if __name__ == "__main__":
    from train_structural_yolo import OUTPUT

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(StructuralLossTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "technical_checks.json", {
        "passed": result.wasSuccessful() and not result.skipped,
        "tests": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
        "test_names": unittest.defaultTestLoader.getTestCaseNames(StructuralLossTests),
    })
    raise SystemExit(0 if result.wasSuccessful() and not result.skipped else 1)
