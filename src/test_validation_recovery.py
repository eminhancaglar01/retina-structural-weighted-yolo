"""Kesilen doğrulama yayınlarını gerçek çıkarım yapmadan sınar."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluate_diameter_repeats import evaluate_run, publish_result, retry_locked, validation_data
from train_baseline_yolo26 import load_json, sha256
from train_random_weight_control import ROOT


class ValidationRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = ROOT/"evaluation/random_lambda_8/seed_42"
        cls.audit = load_json(cls.archive/"sonuclar.json")["checkpoint"]
        cls.positives = validation_data()

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.target = self.root/"seed_42"
        self.staging = self.root/"validation-recover"

    def copy_result(self,folder):
        folder.mkdir()
        for name in ("nesne_tespitleri.csv","sonuclar.json"):
            shutil.copyfile(self.archive/name,folder/name)

    def test_complete_target_is_reused_without_inference(self):
        self.copy_result(self.target)
        before = sha256(self.target/"sonuclar.json")
        with patch("evaluate_diameter_repeats.evaluate") as infer:
            evaluate_run(self.target,self.root,self.audit,self.positives,"random_lambda_8",42)
            infer.assert_not_called()
        self.assertEqual(sha256(self.target/"sonuclar.json"),before)

    def test_complete_legacy_staging_is_recovered_without_inference(self):
        self.copy_result(self.staging)
        with patch("evaluate_diameter_repeats.evaluate") as infer:
            evaluate_run(self.target,self.root,self.audit,self.positives,"random_lambda_8",42)
            infer.assert_not_called()
        self.assertEqual(sha256(self.target/"sonuclar.json"),sha256(self.archive/"sonuclar.json"))
        self.assertFalse(self.staging.exists())

    def test_incomplete_target_is_untouched(self):
        self.target.mkdir()
        marker = self.target/"sonuclar.json"
        marker.write_text("{}",encoding="utf-8")
        self.copy_result(self.staging)
        with patch("evaluate_diameter_repeats.evaluate") as infer, self.assertRaisesRegex(RuntimeError,"olduğu gibi"):
            evaluate_run(self.target,self.root,self.audit,self.positives,"random_lambda_8",42)
            infer.assert_not_called()
        self.assertEqual(marker.read_text(encoding="utf-8"),"{}")
        self.assertTrue(self.staging.exists())

    def test_rename_retries_then_publishes(self):
        self.copy_result(self.staging)
        rename = Path.rename
        attempts = []

        def intermittent(path,destination):
            attempts.append(destination)
            if len(attempts)<3:
                raise PermissionError("Windows access denied fixture")
            return rename(path,destination)

        with patch.object(Path,"rename",intermittent),patch("evaluate_diameter_repeats.sleep") as delay:
            publish_result(self.staging,self.target,self.audit,self.positives,"random_lambda_8",42)
        self.assertEqual(len(attempts),3)
        self.assertEqual(delay.call_count,2)
        self.assertTrue(self.target.is_dir())

    def test_exhausted_retry_preserves_complete_staging(self):
        self.copy_result(self.staging)
        with patch.object(Path,"rename",side_effect=PermissionError("locked")), \
                patch("evaluate_diameter_repeats.sleep"), self.assertRaisesRegex(RuntimeError,"korundu"):
            publish_result(self.staging,self.target,self.audit,self.positives,"random_lambda_8",42)
        self.assertTrue(self.staging.is_dir())
        self.assertFalse(self.target.exists())

    def test_non_lock_errors_are_not_retried(self):
        with patch("evaluate_diameter_repeats.sleep") as delay,self.assertRaises(FileNotFoundError):
            retry_locked(lambda:(self.root/"absent").stat())
        delay.assert_not_called()


if __name__=="__main__":
    unittest.main()
