"""Beş model ailesinin seed eşleştirmeli geliştirme doğrulamasını hazırlar."""

import argparse
from itertools import combinations
from statistics import mean, stdev

from evaluate_diameter_repeats import LABELS, METRICS, MODELS, METRIC_LABELS, contrast_row, evaluate_run, validation_data
from evaluate_lambda_optimization import provenance
from generate_gaps import write_csv, write_json
from report_diameter_repeat_results import verify as verify_previous
from train_baseline_yolo26 import OUTPUT as BASELINE, load_json, loss_rows, sha256
from train_random_weight_control import ROOT, SEEDS, inputs, locked_mapping, make_plan, prepared_path, run_path
from train_diameter_yolo import verify_plan


CONTROL = "random_lambda_8"
FAMILIES = (*MODELS,CONTROL)
DEST = ROOT/"evaluation"


def aggregate(rows):
    indexed = {(r["model"],r["seed"]):r for r in rows}
    if len(rows)!=15 or indexed.keys()!={(m,s) for m in FAMILIES for s in SEEDS}:
        raise ValueError("Beş model ailesi ve üç seed için 15 tekil kayıt gerekir.")
    summaries,differences = [],[]
    for metric in METRICS:
        for model in FAMILIES:
            values = [indexed[model,s][metric] for s in SEEDS]
            summaries.append({"model":model,"olcut":metric,"n":3,"ortalama":mean(values),"ornek_ss":stdev(values)})
        for left,right in combinations(FAMILIES,2):
            scale,unit = (1,"kutu") if metric=="fp" else (100,"yüzde puan")
            values = [scale*(indexed[right,s][metric]-indexed[left,s][metric]) for s in SEEDS]
            differences.append({"referans":left,"model":right,"olcut":metric,"birim":unit,**contrast_row(values)})
    return summaries,differences


def control_runs(values,manifest,weights):
    ready,missing = [],[]
    for seed in SEEDS:
        plan = make_plan(seed,values,manifest)
        assert load_json(prepared_path(seed)/"experiment.json")==plan
        run = run_path(seed)
        needed = ("weights/best.pt","experiment.json","weights.json","results.csv","args.yaml")
        if not all((run/f).is_file() for f in needed) or len(loss_rows(run))!=50:
            missing.append(seed)
            continue
        verify_plan(run,plan,weights)
        assert sha256(run/"weights.json")==plan["weights_sha256"]
        ready.append((seed,run))
    return ready,missing


def save_results(rows,audit,manifest):
    summaries,differences = aggregate(rows)
    for name,records in (("seed_sonuclari.csv",rows),("model_ozetleri.csv",summaries),("eslesmis_farklar.csv",differences)):
        write_csv(DEST/name,records,list(records[0]))
    write_json(DEST/"sonuclar.json",{"split":"val","rol":"geliştirme","guven":.25,"iou":.50,"parca":826,
               "ortak_agirlik":"1 + 2S (gerçek S)","mapping_sha256":manifest["files"]["site_mapping.json"],
               "seed_sonuclari":rows,"ozet":summaries,"eslesmis":differences,"checkpoint_denetimleri":audit})
    names = {**LABELS,CONTROL:"Rastgele λ=8 kontrolü"}
    lines = ["# Rastgele λ=8 kontrolü · geliştirme doğrulaması","",
             "Beş model ailesi aynı 826 parçada seed 42, 43 ve 44 üzerinden değerlendirildi. Ortak ağırlıklı Recall "
             "gerçek S değerlerini kullanır. Rastgele kontrol üç seed’de tek sabit eşleştirmeyi kullanır. "
             "Bulgular geliştirme doğrulamasına ve bu eşleştirmeye aittir.","",
             "| Ölçüt | "+" | ".join(names[k] for k in FAMILIES)+" |",
             "|---|"+"---:|"*len(FAMILIES)]
    for metric in METRICS:
        scale = 1 if metric=="fp" else 100
        selected = [r for r in summaries if r["olcut"]==metric]
        cells = " | ".join(f"{r['ortalama']*scale:.3f} ± {r['ornek_ss']*scale:.3f}".replace(".",",") for r in selected)
        lines.append(f"| {METRIC_LABELS[metric]} | {cells} |")
    lines += ["","## Yapısal modelden rastgele kontrole fark","",
              "| Ölçüt | Seed 42 | Seed 43 | Seed 44 | Ortalama ± örnek SS | Birim |",
              "|---|---:|---:|---:|---:|---|"]
    for row in differences:
        if (row["referans"],row["model"])==("lambda_8",CONTROL):
            nums = " | ".join(f"{row[f'seed_{s}']:+.3f}".replace(".",",") for s in SEEDS)
            spread = f"{row['ortalama']:+.3f} ± {row['ornek_ss']:.3f}".replace(".",",")
            lines.append(f"| {METRIC_LABELS[row['olcut']]} | {nums} | {spread} | {row['birim']} |")
    lines += ["","[Tüm eşleştirilmiş farklar](eslesmis_farklar.csv) · [JSON sonuçları](sonuclar.json)",""]
    (DEST/"rapor.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate",action="store_true",help="Üç kontrol eğitimi tamamlanınca doğrulamayı çalıştır.")
    args = parser.parse_args()
    previous,_ = verify_previous()
    rows = previous["seed_sonuclari"]
    values = inputs()
    manifest,weights = locked_mapping(values)
    ready,missing = control_runs(values,manifest,weights)
    print(f"Önceki dört aile · {len(rows)}/12 doğrulandı · rastgele kontrol {len(ready)}/3 hazır.")
    if missing and args.evaluate:
        parser.error(f"Önce bütün kontrol eğitimleri tamamlanmalı. Eksik seed: {missing}")
    if not args.evaluate:
        return
    positives = validation_data()
    reproduction,settings,*_ = values
    baseline = loss_rows(BASELINE/"main")
    audit = {}
    for seed,run in ready:
        _,fact = provenance(run,settings,baseline,reproduction["initial_sha256"],seed=seed,allow_resume=True)
        audit[f"seed_{seed}"] = fact
        rows.append(evaluate_run(DEST/CONTROL/f"seed_{seed}",run,fact,positives,CONTROL,seed))
    save_results(rows,audit,manifest)
    print(DEST)


if __name__=="__main__":
    main()
