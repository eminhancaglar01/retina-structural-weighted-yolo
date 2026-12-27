"""İnce damar ağırlıklandırması deneylerini hazırlar, isteğe bağlı eğitir veya sürdürür."""

import argparse
from functools import partial

import torch
from ultralytics import YOLO
from ultralytics.utils import YAML

from diameter_yolo_weights import diameter_annotations
from evaluate_lambda_optimization import MODEL_RUNS
from generate_gaps import write_csv, write_json
from structural_yolo_loss import TargetWeights
from train_baseline_yolo26 import DATA, INITIAL, OUTPUT as BASELINE, load_json, sha256
from train_structural_lambda import LambdaTrainer, RUN_KEYS, experiment_options, restore_committed_files, validate_checkpoint
from train_structural_yolo import experiment_inputs


OUTPUT = BASELINE.parent/"final_improvement"/"diameter_weighting"
VARIANTS = {"diameter_only":0,"structural_diameter":8}
SEED = 42


def training_path(variant):
    return OUTPUT/"training"/variant/f"seed_{SEED}"


def plan_experiment(variant):
    coefficient = VARIANTS[variant]
    reproduction,reference = experiment_inputs()
    previous = YAML.load(MODEL_RUNS["λ=8"][0]/"args.yaml")
    if any(previous.get(k)!=v for k,v in reference.items() if k not in RUN_KEYS):
        raise ValueError("Önceki standart ve λ=8 eğitim ayarları ayrışıyor.")
    run = training_path(variant)
    options = experiment_options(previous,run)
    options.update(seed=SEED,save_dir=str(run))
    mean,weights = diameter_annotations(load_json(DATA/"annotations.json"),coefficient)
    plans = {"varyant":variant,"seed":SEED,"lambda":coefficient,
             "D":"clip((12 - cap_piksel) / 5, 0, 1)",
             "ham_w":"1 + D" if not coefficient else "(1 + 8*S) * (1 + D)",
             "train_positive_mean":mean,"ince_damar_aralik":"7 <= cap_piksel < 12",
             "initial_sha256":reproduction["initial_sha256"],
             "data_split_sha256":reproduction["data"]["ayrim_sha256"],
             "data_annotations_sha256":reproduction["data"]["etiket_manifest_sha256"],
             "data_yaml_sha256":reproduction["data_yaml_sha256"],"ultralytics":reproduction["ultralytics"],
             "resolved_optimizer":{"name":"AdamW","lr0":.002,"momentum":.9,"warmup_bias_lr":0.},
             "evaluation":{"split":"val","confidence":.25,"iou":.50,"weight":"1 + 2S","role":"geliştirme"},
             "options":options}
    return plans,weights


def verify_plan(directory,plan,weights):
    if load_json(directory/"experiment.json")!=plan or load_json(directory/"weights.json")!=weights:
        raise ValueError(f"Deney, veri veya ağırlık kaydı farklı: {directory}")


def store_plan(directory,plan,weights):
    directory.mkdir(parents=True,exist_ok=False)
    write_json(directory/"experiment.json",plan)
    write_json(directory/"weights.json",weights)
    write_csv(directory/"weights.csv",weights,list(weights[0]))


def run_experiment(variant,action):
    plan,weights = plan_experiment(variant)
    planned = OUTPUT/"preparation"/variant
    matcher = TargetWeights(DATA,weights)
    if action=="prepare":
        if planned.exists():
            verify_plan(planned,plan,weights)
        else:
            store_plan(planned,plan,weights)
        print(f"Hazır · {variant} · {len(weights)} kayıt · ham ortalama {plan['train_positive_mean']:.9f}")
        return
    verify_plan(planned,plan,weights)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Mevcut eğitim koşulları için CUDA BF16 gerekiyor.")
    run = training_path(variant)
    options = plan["options"]
    if action=="resume":
        verify_plan(run,plan,weights)
        last = run/"weights/last.pt"
        if not last.is_file():
            raise FileNotFoundError(last)
        model = YOLO(str(last))
        validate_checkpoint(model.ckpt,run,options)
        restore_committed_files(model.ckpt,run,last)
        options = {**options,"resume":str(last)}
    else:
        store_plan(run,plan,weights)
        model = YOLO(str(INITIAL))
    model.train(trainer=partial(LambdaTrainer,target_weights=matcher),**options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant",choices=VARIANTS,required=True)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--start",dest="action",action="store_const",const="start",help="Yeni eğitim başlat.")
    actions.add_argument("--resume",dest="action",action="store_const",const="resume",help="Aynı koşunun last.pt dosyasından devam et.")
    args = parser.parse_args()
    run_experiment(args.variant,args.action or "prepare")


if __name__=="__main__":
    main()
