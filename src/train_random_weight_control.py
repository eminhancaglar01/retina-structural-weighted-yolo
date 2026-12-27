"""Dondurulmuş rastgele ağırlık kontrolünü hazırlar, başlatır veya sürdürür."""

import argparse
from functools import partial
from tempfile import TemporaryDirectory
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.utils import YAML

from evaluate_lambda_optimization import MODEL_RUNS
from generate_gaps import write_csv, write_json
from random_weight_control import MAPPING_SEED, build_mapping, training_sites, validate_mapping
from structural_yolo_loss import TargetWeights, normalized_annotations
from train_baseline_yolo26 import DATA, INITIAL, OUTPUT as BASELINE, load_json, sha256
from train_diameter_yolo import store_plan, verify_plan
from train_structural_lambda import LambdaTrainer, RUN_KEYS, experiment_options, restore_committed_files, validate_checkpoint
from train_structural_yolo import experiment_inputs


ROOT = BASELINE.parent/"final_improvement"/"random_weight_control"
LOCK = ROOT/"mapping"
SEEDS = (42,43,44)


def inputs():
    reproduction,baseline = experiment_inputs()
    historical,metadata = MODEL_RUNS["λ=8"]
    original_args = YAML.load(historical/"args.yaml")
    if any(v!=original_args.get(k) for k,v in baseline.items() if k not in RUN_KEYS):
        raise ValueError("Arşivlenmiş λ=8 eğitim ayarları ayrışıyor.")
    annotations = load_json(DATA/"annotations.json")
    archived = load_json(metadata/"weights.json")
    mean,expected = normalized_annotations(annotations,8)
    previous = load_json(metadata/"experiment.json")
    assert archived==expected and previous["train_positive_mean"]==mean
    assert previous["initial_sha256"]==reproduction["initial_sha256"]
    assert previous["data_annotations_sha256"]==reproduction["data"]["etiket_manifest_sha256"]
    return reproduction,original_args,annotations,archived,mean,sha256(metadata/"weights.json")


def lock_header(values):
    reproduction,_,_,_,mean,original_hash = values
    return {"mapping_seed":MAPPING_SEED,"generator":"NumPy PCG64","scope":"train positives by (source, x, y)",
            "policy":"fixed-point-free permutation; accept on identities only",
            "lambda":8,"train_positive_mean":mean,"source_weights_sha256":original_hash,
            "annotation_sha256":reproduction["data"]["etiket_manifest_sha256"]}


def locked_mapping(values,prepare=False):
    _,_,annotations,archived,mean,_ = values
    header = lock_header(values)
    if not LOCK.exists():
        if not prepare:
            raise FileNotFoundError(f"Önce mapping planını hazırla: {LOCK}")
        rows,pairs = build_mapping(annotations,archived,mean)
        ROOT.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(prefix="mapping-",dir=ROOT) as dirname:
            staging = Path(dirname)
            write_json(staging/"weights.json",rows)
            write_csv(staging/"weights.csv",rows,list(rows[0]))
            write_json(staging/"site_mapping.json",pairs)
            write_csv(staging/"site_mapping.csv",pairs,list(pairs[0]))
            hashes = {p.name:sha256(p) for p in staging.iterdir()}
            write_json(staging/"manifest.json",{**header,"files":hashes})
            staging.rename(LOCK)
    manifest = load_json(LOCK/"manifest.json")
    assert {k:v for k,v in manifest.items() if k!="files"}==header
    assert set(manifest["files"])=={"weights.json","weights.csv","site_mapping.json","site_mapping.csv"}
    for name,digest in manifest["files"].items():
        assert sha256(LOCK/name)==digest
    rows,pairs = [load_json(LOCK/name) for name in ("weights.json","site_mapping.json")]
    validate_mapping(rows,archived,pairs,mean)
    old,new = (training_sites(annotations,r) for r in (archived,rows))
    targets,donors = set(),set()
    for link in pairs:
        a,b = ((link[f"{k}_kaynak"],link[f"{k}_x"],link[f"{k}_y"]) for k in ("alici","verici"))
        assert a!=b and a not in targets and b not in donors
        targets.add(a)
        donors.add(b)
        old_row,new_row,donor = old[a][0][1],new[a][0][1],old[b][0][1]
        for field in ("ham_w","egitim_w"):
            assert new_row[field]==donor[field]==link[f"yeni_{field}"]
            assert old_row[field]==link[f"eski_{field}"]
        assert old_row["S"]==link["gercek_S"] and old[a][0][0]["cap_piksel"]==link["gercek_cap_px"]
    assert targets==donors==old.keys()
    return manifest,rows


def run_path(seed):
    return ROOT/"training"/f"seed_{seed}"


def prepared_path(seed):
    return ROOT/"preparation"/f"seed_{seed}"


def make_plan(seed,values,manifest):
    if seed not in SEEDS:
        raise ValueError("Geçerli eğitim seed değerleri 42, 43 ve 44.")
    reproduction,original_args,*_ = values
    run = run_path(seed)
    options = experiment_options(original_args,run)
    options.update(seed=seed,save_dir=str(run))
    return {"model":"random_lambda_8","seed":seed,"mapping_seed":MAPPING_SEED,
            "mapping_sha256":manifest["files"]["site_mapping.json"],
            "weights_sha256":manifest["files"]["weights.json"],"mapping_manifest_sha256":sha256(LOCK/"manifest.json"),
            "initial_sha256":reproduction["initial_sha256"],"data_split_sha256":reproduction["data"]["ayrim_sha256"],
            "data_annotations_sha256":reproduction["data"]["etiket_manifest_sha256"],
            "data_yaml_sha256":reproduction["data_yaml_sha256"],"train_positive_mean":manifest["train_positive_mean"],
            "ultralytics":reproduction["ultralytics"],"options":options}


def run_control(seed,action):
    values = inputs()
    manifest,rows = locked_mapping(values,prepare=action=="prepare")
    plan = make_plan(seed,values,manifest)
    prepared = prepared_path(seed)
    matcher = TargetWeights(DATA,rows)
    if action=="prepare":
        if not prepared.exists():
            prepared.mkdir(parents=True)
            write_json(prepared/"experiment.json",plan)
        assert load_json(prepared/"experiment.json")==plan
        print(f"Hazır · seed {seed} · {prepared}")
        return
    assert load_json(prepared/"experiment.json")==plan
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Kayıtlı protokol CUDA BF16 gerektirir.")
    options = plan["options"]
    run = run_path(seed)
    if action=="resume":
        verify_plan(run,plan,rows)
        assert sha256(run/"weights.json")==plan["weights_sha256"]
        last = run/"weights/last.pt"
        if not last.is_file():
            raise FileNotFoundError(last)
        model = YOLO(str(last))
        validate_checkpoint(model.ckpt,run,options)
        restore_committed_files(model.ckpt,run,last)
        options = {**options,"resume":str(last)}
    elif action=="start":
        store_plan(run,plan,rows)
        assert sha256(run/"weights.json")==plan["weights_sha256"]
        model = YOLO(str(INITIAL))
    else:
        raise ValueError(f"Geçersiz işlem: {action}")
    model.train(trainer=partial(LambdaTrainer,target_weights=matcher),**options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",choices=SEEDS,type=int,required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--start",dest="action",action="store_const",const="start")
    group.add_argument("--resume",dest="action",action="store_const",const="resume")
    args = parser.parse_args()
    run_control(args.seed,args.action or "prepare")


if __name__=="__main__":
    main()
