"""Çap ağırlıklı YOLO26n için seed 43 ve 44 koşularını hazırlar ve sürdürür."""

import argparse
from functools import partial

import torch
from ultralytics import YOLO

from structural_yolo_loss import TargetWeights
from train_baseline_yolo26 import DATA, INITIAL, sha256
from train_diameter_yolo import OUTPUT, VARIANTS, plan_experiment, store_plan, training_path, verify_plan
from train_structural_lambda import LambdaTrainer, restore_committed_files, validate_checkpoint


REPEATS = OUTPUT/"repeats"
SEEDS = (43,44)


def repeat_path(variant,seed):
    return REPEATS/"training"/variant/f"seed_{seed}"


def preparation_path(variant,seed):
    return REPEATS/"preparation"/variant/f"seed_{seed}"


def repeat_plan(variant,seed):
    if variant not in VARIANTS or seed not in SEEDS:
        raise ValueError("Yalnız kayıtlı çap varyantları ve seed 43/44 desteklenir.")
    original,weights = plan_experiment(variant)
    canonical = OUTPUT/"preparation"/variant
    verify_plan(canonical,original,weights)
    verify_plan(training_path(variant),original,weights)
    run = repeat_path(variant,seed)
    options = {**original["options"],"seed":seed,"project":str(run.parent),"name":run.name,"save_dir":str(run)}
    return {**original,"seed":seed,"options":options},weights


def check_manifest(directory,variant,plan,weights):
    verify_plan(directory,plan,weights)
    canonical = OUTPUT/"preparation"/variant
    for name in ("weights.csv","weights.json"):
        if sha256(directory/name)!=sha256(canonical/name):
            raise ValueError(f"Seed 42 ağırlık manifestiyle uyuşmuyor: {directory/name}")


def run_repeat(variant,seed,action):
    plan,weights = repeat_plan(variant,seed)
    prepared = preparation_path(variant,seed)
    matcher = TargetWeights(DATA,weights)
    if action=="prepare":
        if not prepared.exists():
            store_plan(prepared,plan,weights)
        check_manifest(prepared,variant,plan,weights)
        print(f"Hazır · {variant} · seed {seed} · {len(weights)} kayıt · {prepared}")
        return
    check_manifest(prepared,variant,plan,weights)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Kayıtlı koşullar CUDA BF16 gerektirir.")
    run = repeat_path(variant,seed)
    options = plan["options"]
    if action=="resume":
        check_manifest(run,variant,plan,weights)
        last = run/"weights/last.pt"
        if not last.is_file():
            raise FileNotFoundError(last)
        model = YOLO(str(last))
        validate_checkpoint(model.ckpt,run,options)
        restore_committed_files(model.ckpt,run,last)
        options = {**options,"resume":str(last)}
    elif action=="start":
        store_plan(run,plan,weights)
        check_manifest(run,variant,plan,weights)
        model = YOLO(str(INITIAL))
    else:
        raise ValueError(f"Geçersiz işlem: {action}")
    model.train(trainer=partial(LambdaTrainer,target_weights=matcher),**options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant",choices=VARIANTS,required=True)
    parser.add_argument("--seed",choices=SEEDS,required=True,type=int)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--start",dest="action",action="store_const",const="start",help="Yeni koşu başlat.")
    action.add_argument("--resume",dest="action",action="store_const",const="resume",help="Aynı koşunun last.pt dosyasından devam et.")
    args = parser.parse_args()
    run_repeat(args.variant,args.seed,args.action or "prepare")


if __name__=="__main__":
    main()
