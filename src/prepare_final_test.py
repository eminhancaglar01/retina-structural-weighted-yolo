"""Model çıktılarından bağımsız, resmî FIVES test parçalarını üretir."""

import hashlib
import os
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from generate_gaps import write_csv, write_json
from inspect_dataset import PROJECT_ROOT, png_paths
from prepare_yolo_gap_full import OUTPUT as TRAIN_DATA, generate
from prepare_yolo_gap_pilot import sha256
from train_baseline_yolo26 import INITIAL, load_json


RUNS = PROJECT_ROOT / "runs"
ROOT = RUNS / "final_test"
DATA = TRAIN_DATA.parent / "yolo_gap_test"
RAW = PROJECT_ROOT / "data/raw/fives"
CUTOFF = .32336
CONF = .25
BOOT_REPS = 10_000
BOOT_SEED = 42
SEEDS = (42, 43, 44)
MODELS = ("standart", "lambda_8")
WEIGHTS = {
    (model, seed): RUNS / relative / "weights/best.pt"
    for model, seed, relative in (
        ("standart", 42, "baseline_yolo26/main"),
        ("lambda_8", 42, "structural_yolo26_lambda/lambda_8-2"),
        *((model, seed, f"repeat_experiments/{model}/seed_{seed}")
          for model in MODELS for seed in SEEDS[1:]),
    )
}


def inventory():
    folders = [RAW, PROJECT_ROOT / "src", TRAIN_DATA, TRAIN_DATA.with_name("yolo_gap_pilot")]
    folders.extend(folder for folder in RUNS.iterdir() if folder.is_dir() and folder != ROOT)
    paths = sorted(path for folder in folders for path in folder.rglob("*")
                   if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".cache")
    return {path.relative_to(PROJECT_ROOT).as_posix(): sha256(path) for path in paths}


def config():
    previous = load_json(RUNS / "repeat_experiments/evaluation/report.json")
    optimization = load_json(RUNS / "lambda_optimization/sonuclar.json")
    reproduction = load_json(RUNS / "baseline_yolo26/reproduction.json")
    assert sha256(INITIAL) == reproduction["initial_sha256"] == optimization["initial_sha256"]
    assert sha256(TRAIN_DATA/"source_split.json") == optimization["data_split_sha256"]
    assert sha256(TRAIN_DATA/"annotations.json") == optimization["data_annotation_sha256"]
    hashes = {}
    for (model, seed), path in WEIGHTS.items():
        digest = sha256(path)
        known = (optimization["audit"]["Standart" if model=="standart" else "λ=8"]
                 if seed==42 else previous["training_audit"][f"{model}/seed_{seed}"])
        assert digest == known["best_sha256"]
        hashes[f"{model}/{seed}"] = {"path":path.relative_to(PROJECT_ROOT).as_posix(),"sha256":digest}
    repair_record = load_json(RUNS/"repair_optimization/summary.json")
    frozen = RUNS/"repair_optimization/frozen.json"
    original = RUNS/"vessel_repair/calibration.json"
    assert sha256(frozen)==repair_record["frozen_sha256"]
    assert load_json(frozen)["parametreler"]==repair_record["v2"]
    assert load_json(original)["parametreler"]==repair_record["v1"]
    assert repair_record["model_sha256"]=={model:hashes[f"{model}/42"]["sha256"] for model in MODELS}
    return {"models":hashes, "coco_sha256":sha256(INITIAL), "data_split_sha256":optimization["data_split_sha256"],
            "v1":repair_record["v1"],"v2":repair_record["v2"],"v1_json_sha256":sha256(original),
            "v2_json_sha256":sha256(frozen),"lambda":8,"confidence":CONF,"pr_iou":.5,"val_min_conf":.001,
            "size":512,"high_cutoff":CUTOFF,"common_eval_weight":"1 + 2S","bootstrap_n":BOOT_REPS,
            "bootstrap_seed":BOOT_SEED,"generation_seed":42,"official_dataset":"10.6084/m9.figshare.19688169.v1"}


def pixel_digest(path):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return hashlib.sha256(str(rgb.size).encode("ascii") + rgb.tobytes()).hexdigest()


def prepare(*, dataset_only=False):
    ROOT.mkdir(parents=True,exist_ok=True)
    if not dataset_only:
        lock = ROOT/"frozen_protocol.json"
        protocol = config()
        if lock.exists():
            assert load_json(lock) == protocol
        else:
            write_json(lock, protocol)
            write_json(ROOT/"input_sha256.json", inventory())
        assert (ROOT/"input_sha256.json").is_file()
    if DATA.exists():
        raise FileExistsError(DATA)
    photos, masks = (png_paths(RAW/"test"/name) for name in ("Original","Ground truth"))
    training = png_paths(RAW/"train"/"Original")
    assert len(photos)==200 and photos.keys()==masks.keys()
    with ProcessPoolExecutor(max_workers=4) as pool:
        train_digests = set(pool.map(pixel_digest, training.values()))
        test_digests = dict(zip(photos, pool.map(pixel_digest,photos.values()),strict=True))
    leaked = sorted(name for name,digest in test_digests.items() if digest in train_digests)
    eligible = sorted(photos.keys()-set(leaked))
    clusters = defaultdict(list)
    for name in eligible:
        clusters[test_digests[name]].append(name)
    source_group = {name:names[0] for names in clusters.values() for name in names}
    write_json(ROOT/"leakage_audit.json", {
        "official_sources":len(photos),"cross_split_exact_rgb_excluded":leaked,
        "test_duplicate_groups":[names for names in clusters.values() if len(names)>1],
        "rgb_hash":test_digests,"source_bootstrap_group":source_group,
        "independent_rgb_clusters":len(clusters),"patient_level_verified":False,
    })
    print(f"Test kaynakları {len(eligible)}/200 · RGB örtüşme {len(leaked)} · küme {len(clusters)}",flush=True)
    with TemporaryDirectory(prefix="fives-final-",dir=DATA.parent) as directory:
        stage = Path(directory)/DATA.name
        for folder in ("images/test","labels/test"):
            (stage/folder).mkdir(parents=True)
        jobs = [(stage,"test",index,name,photos[name],masks[name],seed)
                for index,(name,seed) in enumerate(zip(eligible,np.random.SeedSequence(42).spawn(len(eligible)),strict=True))]
        records, searches, rejected = [], [], []
        with ProcessPoolExecutor(max_workers=min(4,os.cpu_count() or 1)) as pool:
            for index,(rows,scanned,invalid) in enumerate(pool.map(generate,jobs),1):
                records.extend(rows)
                searches.extend(scanned)
                rejected.extend(invalid)
                if index%25==0:
                    print(f"{index}/{len(jobs)} test kaynağı",flush=True)
        assert {row["kaynak"] for row in records}==set(eligible)
        for row in records:
            row["bootstrap_kume"] = source_group[row["kaynak"]]
        assert len({row["goruntu"] for row in records})==len(records)
        # Ultralytics şema anahtarları eğitim/veri yollarına işaret eder. Değerlendirme split=test kullanır.
        (stage/"data.yaml").write_text("train: ../yolo_gap_full/images/train\nval: ../yolo_gap_full/images/val\n"
                                     "test: images/test\nchannels: 3\nnames:\n  0: gap\n",encoding="utf-8")
        write_json(stage/"annotations.json",records)
        write_json(stage/"source_searches.json",searches)
        write_json(stage/"invalid_attempts.json",rejected)
        write_json(stage/"dataset_report.json",{
            "official_sources":200,"used_sources":len(eligible),"records":len(records),"target_records":1400,
            "distribution":dict(Counter(r.get("tur","negatif") for r in records)),
            "rejections":len(rejected),"missing_sites":[r for r in searches if not r["secildi"]],
            "manifest_sha256":sha256(stage/"annotations.json"),"yaml_sha256":sha256(stage/"data.yaml"),
        })
        shutil.move(stage, DATA)
    print(f"Test veri seti · {len(records)} parça · {DATA}",flush=True)


if __name__ == "__main__":
    prepare()
