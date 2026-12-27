"""Kesi düzeyindeki sabit eşleştirmeyi ve ortak ölçüm sözleşmesini sınar."""

import unittest
from unittest.mock import Mock, patch
from pathlib import Path

from evaluate_random_weight_control import CONTROL, FAMILIES, METRICS, aggregate
from random_weight_control import build_mapping, training_sites
from train_random_weight_control import LOCK, SEEDS, inputs, locked_mapping, make_plan, prepared_path, run_control, run_path
from train_baseline_yolo26 import load_json


class RandomControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.values = inputs()
        cls.manifest,cls.rows = locked_mapping(cls.values)

    def test_mapping_is_repeatable_and_preserves_three_size_groups(self):
        _,_,annotations,archived,mean,_ = self.values
        rows,links = build_mapping(annotations,archived,mean)
        self.assertEqual(rows,self.rows)
        self.assertEqual(links,load_json(LOCK/"site_mapping.json"))
        sites = training_sites(annotations,rows)
        self.assertEqual(len(sites),960)
        self.assertTrue(all(len(group)==3 for group in sites.values()))

    def test_bad_group_and_tampered_weights_are_rejected(self):
        _,_,annotations,archived,_,_ = self.values
        trial = [{**r,"egitim_w":r["egitim_w"]+.1} if i==0 else r for i,r in enumerate(archived)]
        with self.assertRaises(ValueError):
            training_sites(annotations,trial)
        mapping = {r["goruntu"]:r for r in self.rows}
        for old in archived:
            if old["bolum"]=="val" or old["nesne_indeksi"] is None:
                self.assertEqual(old,mapping[old["goruntu"]])
            else:
                self.assertEqual(old["S"],mapping[old["goruntu"]]["S"])

    def test_only_seed_and_path_change_across_training_plans(self):
        routes = set()
        original = self.values[1]
        for seed in SEEDS:
            plan = make_plan(seed,self.values,self.manifest)
            self.assertEqual(load_json(prepared_path(seed)/"experiment.json"),plan)
            self.assertEqual(plan["mapping_sha256"],self.manifest["files"]["site_mapping.json"])
            self.assertEqual(plan["weights_sha256"],self.manifest["files"]["weights.json"])
            self.assertEqual(plan["options"]["seed"],seed)
            for key in ("epochs","imgsz","batch","amp","optimizer","lr0","fliplr","mosaic"):
                self.assertEqual(plan["options"][key],original[key])
            routes.add(plan["options"]["save_dir"])
        self.assertEqual(len(routes),3)

    def test_resume_uses_same_seed_checkpoint_and_validates_state(self):
        seed = 44
        actual = make_plan(seed,self.values,self.manifest)
        with patch("train_random_weight_control.inputs",return_value=self.values), \
                patch("train_random_weight_control.locked_mapping",return_value=(self.manifest,self.rows)), \
                patch("train_random_weight_control.TargetWeights"), \
                patch("train_random_weight_control.verify_plan") as verify, \
                patch("train_random_weight_control.YOLO") as yolo, \
                patch("train_random_weight_control.validate_checkpoint") as check, \
                patch("train_random_weight_control.restore_committed_files") as restore, \
                patch("train_random_weight_control.torch.cuda.is_available",return_value=True), \
                patch("train_random_weight_control.torch.cuda.is_bf16_supported",return_value=True), \
                patch("train_random_weight_control.sha256",side_effect=lambda p:actual["weights_sha256"]
                      if p.name=="weights.json" else actual["mapping_manifest_sha256"]), \
                patch.object(Path,"is_file",return_value=True):
            yolo.return_value.ckpt = Mock()
            run_control(seed,"resume")
            run = run_path(seed)
            last = run/"weights/last.pt"
            verify.assert_called_once_with(run,actual,self.rows)
            check.assert_called_once_with(yolo.return_value.ckpt,run,actual["options"])
            restore.assert_called_once_with(yolo.return_value.ckpt,run,last)
            self.assertEqual(yolo.return_value.train.call_args.kwargs["resume"],str(last))

    def test_paired_differences_fp_units_and_missing_records(self):
        rows = [{"model":m,"seed":s,**{k:i*(s-41) for k in METRICS}}
                for i,m in enumerate(FAMILIES) for s in SEEDS]
        stats,diffs = aggregate(rows[::-1])
        self.assertEqual((len(stats),len(diffs)),(35,70))
        focus = {r["olcut"]:r for r in diffs if r["model"]==CONTROL and r["referans"]=="lambda_8"}
        self.assertEqual((focus["fp"]["ortalama"],focus["fp"]["ornek_ss"]),(6,3))
        self.assertEqual((focus["recall"]["ortalama"],focus["recall"]["ornek_ss"]),(600,300))
        with self.assertRaises(ValueError):
            aggregate(rows[:-1])


if __name__=="__main__":
    unittest.main()
