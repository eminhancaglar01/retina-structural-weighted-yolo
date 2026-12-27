"""Teslim kopyası için proje köküne göre çözümlenen çalışma komutları."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src"))

FAMILIES = ("standart","lambda_2","lambda_4","lambda_8","diameter_only","structural_diameter","random_lambda_8")
FULL = ROOT/"data/processed/yolo_gap_full"
TEST = ROOT/"data/processed/yolo_gap_test"
CONFIG = ROOT/"config"
RUNS = ROOT/"runs/portable"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(path):
    if not path.exists():
        raise SystemExit(f"Gerekli yerel girdi eksik: {path}")
    return path


def verify_text(path,expected):
    raw = require(path).read_bytes()
    lf = raw.replace(b"\r\n",b"\n")
    if expected not in {hashlib.sha256(s).hexdigest() for s in (raw,lf,lf.replace(b"\n",b"\r\n"))}:
        raise SystemExit(f"Kayıtlı veri kimliğiyle uyuşmuyor: {path}")


def verify_dataset(split):
    cfg = read(CONFIG/"experiment.json")
    directory = TEST if split=="test" else FULL
    kind = "test" if split=="test" else "train"
    verify_text(directory/"annotations.json",cfg[f"{kind}_annotations_sha256"])
    verify_text(directory/"data.yaml",cfg[f"{kind}_yaml_sha256"])
    if kind=="train":
        verify_text(directory/"source_split.json",cfg["source_split_sha256"])
    require(directory/f"images/{split}")
    require(directory/f"labels/{split}")
    return directory


def prepare(split):
    raw = ROOT/"data/raw/fives"/split
    require(raw/"Original")
    require(raw/"Ground truth")
    (ROOT/"data/processed").mkdir(parents=True,exist_ok=True)
    if split=="train":
        from prepare_yolo_gap_full import main
        main()
        verify_dataset("train")
    else:
        from prepare_final_test import prepare as generate
        verify_dataset("val")
        require(ROOT/"data/raw/fives/train/Original")
        generate(dataset_only=True)
        verify_dataset("test")


def select_trainer(family,records,cfg):
    from diameter_yolo_weights import diameter_annotations
    from random_weight_control import build_mapping
    from structural_yolo_loss import TargetWeights, normalized_annotations
    from train_repeat_experiments import RepeatStandardTrainer
    from train_structural_lambda import LambdaTrainer

    if family=="standart":
        return RepeatStandardTrainer,None
    coefficient = {"lambda_2":2,"lambda_4":4,"lambda_8":8,"diameter_only":0,
                   "structural_diameter":8,"random_lambda_8":8}[family]
    if family in ("diameter_only","structural_diameter"):
        _,rows = diameter_annotations(records,coefficient)
    else:
        mean,rows = normalized_annotations(records,coefficient)
        if family=="random_lambda_8":
            rows,_ = build_mapping(records,rows,mean)
            payload = (json.dumps(rows,ensure_ascii=False,indent=2)+"\n").encode("utf-8")
            hashes = {hashlib.sha256(p).hexdigest() for p in (payload,payload.replace(b"\n",b"\r\n"))}
            if cfg["random_weights_sha256"] not in hashes:
                raise SystemExit("Rastgele eşleştirme arşiv ağırlıklarıyla uyuşmuyor.")
    return partial(LambdaTrainer,target_weights=TargetWeights(FULL,rows)),rows


def train(args):
    cfg = read(CONFIG/"experiment.json")
    verify_dataset("train")
    verify_dataset("val")
    initial = require(args.initial).resolve()
    from prepare_yolo_gap_pilot import sha256
    if sha256(initial)!=cfg["initial_sha256"]:
        raise SystemExit("COCO başlangıç ağırlığı arşiv kimliğiyle eşleşmiyor.")
    import torch
    from ultralytics import YOLO
    from generate_gaps import write_json
    from train_structural_lambda import validate_checkpoint, restore_committed_files

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("Arşiv protokolü CUDA BF16 destekli GPU gerektirir.")
    run = RUNS/"training"/args.family/f"seed_{args.seed}"
    trainer,rows = select_trainer(args.family,read(FULL/"annotations.json"),cfg)
    overrides = {**cfg["options"],"data":str(FULL/"data.yaml"),"seed":args.seed,"project":str(run.parent),
                 "name":run.name,"save_dir":str(run),"resume":False}
    plan = {"family":args.family,"seed":args.seed,"initial_sha256":cfg["initial_sha256"],
            "data_annotations_sha256":cfg["train_annotations_sha256"],"options":overrides}
    if args.resume:
        if read(require(run/"experiment.json"))!=plan or (rows is not None and read(require(run/"weights.json"))!=rows):
            raise SystemExit("Devam için aynı yerel deney planı gerekli.")
        last = require(run/"weights/last.pt")
        model = YOLO(str(last))
        validate_checkpoint(model.ckpt,run,overrides)
        restore_committed_files(model.ckpt,run,last)
        overrides = {**overrides,"resume":str(last)}
    else:
        run.mkdir(parents=True,exist_ok=False)
        write_json(run/"experiment.json",plan)
        if rows is not None:
            write_json(run/"weights.json",rows)
        model = YOLO(str(initial))
    model.train(trainer=trainer,**overrides)


def evaluate(args):
    data = verify_dataset(args.split)
    checkpoint = require(args.checkpoint).resolve()
    out = RUNS/"evaluation"/args.split/args.name/f"seed_{args.seed}"
    if out.exists():
        raise SystemExit(f"Değerlendirme hedefi zaten var: {out}")
    from generate_gaps import write_json
    from prepare_yolo_gap_pilot import sha256

    if args.split=="val":
        from evaluate_diameter_yolo import thin_recall
        from evaluate_lambda_optimization import evaluate as validation
        positives = {r["goruntu"]:r for r in read(data/"annotations.json")
                     if r["bolum"]=="val" and r["kutu_xyxy"] is not None}
        score,found = validation(None,args.name,positives,output=out,checkpoint=checkpoint)
        out.mkdir(parents=True,exist_ok=True)
        write_json(out/"metrics.json",{"split":"val","seed":args.seed,"checkpoint_sha256":sha256(checkpoint),
                                      **score,**thin_recall(positives,found)})
    else:
        from capture_final_family_test import evaluate_new
        import capture_final_family_test as acquisition
        # Değerlendiricinin sabit test girdisini koru, çıktıyı bu koşuya yönlendir.
        acquisition.ROOT = out
        (out/"captures").mkdir(parents=True,exist_ok=False)
        rows = read(data/"annotations.json")
        result = evaluate_new(rows,args.name,args.seed,checkpoint,{"best_sha256":sha256(checkpoint)})
        from diameter_yolo_weights import is_thin
        subset = [r for r in result["parts"] if r["gt"] and is_thin(r["cap_piksel"])]
        write_json(out/"metrics.json",{"split":"test",**result["metrics"],"thin_n":len(subset),
                                      "thin_recall":sum(r["tp"] for r in subset)/len(subset)})
    print(out)


def repair(args):
    import numpy as np
    from PIL import Image
    from generate_gaps import write_json
    from inspect_dataset import read_png,mask_plane
    if args.version=="v1":
        from repair_vessels import Parameters,repair_vessels
    else:
        from repair_vessels_v2 import Parameters,repair_vessels
    for p in (args.output,args.audit):
        if p.exists():
            raise SystemExit(f"Çıktı zaten var: {p}")
    with Image.open(require(args.photo)) as img:
        photo = np.asarray(img.convert("RGB"))
    mask = mask_plane(read_png(require(args.mask))[0])>0
    boxes = read(require(args.boxes))
    fixed,decisions = repair_vessels(photo,mask,boxes,Parameters(**read(CONFIG/f"repair_{args.version}.json")))
    for p in (args.output,args.audit):
        p.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(fixed.astype(np.uint8)*255).save(args.output)
    write_json(args.audit,decisions)


def probe(_):
    cfg = read(CONFIG/"experiment.json")
    for relative,key in (("source_split.json","source_split_sha256"),("data.yaml","train_yaml_sha256")):
        verify_text(CONFIG/relative,cfg[key])
    inventory = read(ROOT/"results/training_inventory.json")
    assert len(inventory)==17 and all(r["epochs"]==50 for r in inventory)
    for r in inventory:
        assert (ROOT/"results/training"/r["run"]/"results.csv").is_file()
    print(f"Yerel yapılandırma ve 17 arşiv koşusu doğrulandı. Proje kökü {ROOT.name}")
    for path in (ROOT/"data/raw/fives",FULL,TEST,ROOT/"weights/yolo26n.pt"):
        print(f"{path.relative_to(ROOT).as_posix()} · {'var' if path.exists() else 'yerel girdi gerekli'}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    sub.add_parser("check").set_defaults(action=probe)
    data = sub.add_parser("prepare")
    data.add_argument("--split",choices=("train","test"),required=True)
    data.set_defaults(action=lambda args:prepare(args.split))
    t = sub.add_parser("train")
    t.add_argument("--family",choices=FAMILIES,required=True)
    t.add_argument("--seed",type=int,choices=(42,43,44),default=42)
    t.add_argument("--initial",type=Path,required=True)
    t.add_argument("--resume",action="store_true")
    t.set_defaults(action=train)
    val = sub.add_parser("evaluate")
    val.add_argument("--split",choices=("val","test"),required=True)
    val.add_argument("--checkpoint",type=Path,required=True)
    val.add_argument("--name",required=True,choices=FAMILIES)
    val.add_argument("--seed",type=int,choices=(42,43,44),default=42)
    val.set_defaults(action=evaluate)
    z = sub.add_parser("repair")
    z.add_argument("--version",choices=("v1","v2"),default="v2")
    for name in ("photo","mask","boxes","output","audit"):
        z.add_argument(f"--{name}",type=Path,required=True)
    z.set_defaults(action=repair)
    args = p.parse_args()
    args.action(args)


if __name__=="__main__":
    main()
