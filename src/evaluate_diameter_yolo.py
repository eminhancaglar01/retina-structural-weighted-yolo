"""Tamamlanan çap ağırlıklı deneyleri yalnız geliştirme doğrulamasıyla ölçer."""

import argparse

from diameter_yolo_weights import is_thin
from evaluate_baseline_yolo26 import FIXED_CONF, IOU
from evaluate_lambda_optimization import evaluate, provenance
from generate_gaps import write_csv, write_json
from train_baseline_yolo26 import DATA, OUTPUT as BASELINE, load_json, loss_rows, sha256
from train_diameter_yolo import OUTPUT, SEED, VARIANTS, plan_experiment, training_path, verify_plan
from train_structural_yolo import experiment_inputs


def thin_recall(positives,matched):
    if matched.keys()!=positives.keys():
        raise ValueError("Doğrulama etiketleri ile eşleşme kayıtları farklı.")
    keys = [key for key,r in positives.items() if is_thin(r["cap_piksel"])]
    detected = sum(matched[key] for key in keys)
    return {"thin_n":len(keys),"thin_tp":detected,"thin_fn":len(keys)-detected,
            "thin_recall":detected/len(keys) if keys else None}


def validation_data():
    records = [r for r in load_json(DATA/"annotations.json") if r["bolum"]=="val"]
    positives = {r["goruntu"]:r for r in records if r["kutu_xyxy"] is not None}
    assert len(records)==826 and len(positives)==708
    return positives


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant",choices=VARIANTS,required=True)
    args = parser.parse_args()
    run = training_path(args.variant)
    if not (run/"weights/best.pt").is_file():
        parser.error(f"Tamamlanmış eğitim bulunamadı: {run}")
    plan,weights = plan_experiment(args.variant)
    verify_plan(run,plan,weights)
    reproduction,baseline = experiment_inputs()
    _,audit = provenance(run,baseline,loss_rows(BASELINE/"main"),reproduction["initial_sha256"],seed=SEED,allow_resume=True)
    positives = validation_data()
    out = OUTPUT/"evaluation"/args.variant/f"seed_{SEED}"
    out.mkdir(parents=True,exist_ok=False)
    cache = DATA/"labels/val.cache"
    previous = sha256(cache)
    score,matched = evaluate(run,f"{args.variant}_{SEED}",positives,output=out)
    assert sha256(cache)==previous and score["confidence"]==FIXED_CONF and score["iou"]==IOU
    result = {"varyant":args.variant,"seed":SEED,"split":"val","rol":"geliştirme",
              "validation_images":826,"validation_objects":708,"thin_band":"7 <= çap < 12 px",
              **score,**thin_recall(positives,matched)}
    write_json(out/"sonuclar.json",{"metrics":result,"checkpoint":audit,"ortak_agirlik":"1 + 2S"})
    write_csv(out/"performans.csv",[result],list(result))
    detail = [{"goruntu":key,"kaynak":r["kaynak"],"cap_piksel":r["cap_piksel"],"S":r["S"],
               "ince":is_thin(r["cap_piksel"]),"tespit":matched[key]} for key,r in positives.items()]
    write_csv(out/"nesne_tespitleri.csv",detail,list(detail[0]))
    print(f"Geliştirme doğrulaması · {out}")


if __name__=="__main__":
    main()
