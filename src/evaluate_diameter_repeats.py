"""Dört model ailesini aynı üç seed ve geliştirme doğrulamasında karşılaştırır."""

import argparse
import csv
from itertools import combinations
from math import isfinite
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory, mkdtemp
from time import sleep

import numpy as np

from capture_confidence_validation import ROOT as CONFIDENCE_ARCHIVE, setup as historical_inputs
from evaluate_baseline_yolo26 import FIXED_CONF, IOU, threshold_metrics
from evaluate_diameter_yolo import thin_recall, validation_data
from evaluate_lambda_optimization import evaluate, provenance
from generate_gaps import write_csv, write_json
from train_baseline_yolo26 import DATA, OUTPUT as BASELINE, load_json, loss_rows, sha256
from train_diameter_repeats import REPEATS, SEEDS, check_manifest, preparation_path, repeat_path, repeat_plan
from train_diameter_yolo import OUTPUT, VARIANTS, plan_experiment, training_path
from train_structural_yolo import experiment_inputs


ALL_SEEDS = (42,*SEEDS)
MODELS = ("standart","lambda_8","diameter_only","structural_diameter")
METRICS = ("map50_95","precision","recall","f1","weighted_recall","thin_recall","fp")
LABELS = dict(zip(MODELS,("Standart","λ=8","Yalnız çap","Yapısal önem × çap"),strict=True))
METRIC_LABELS = dict(zip(METRICS,("mAP50–95","Precision","Recall","F1","Ağırlıklı Recall","İnce damar Recall","FP"),strict=True))
DEST = REPEATS/"evaluation"


def summarize(rows):
    index = {(r["model"],r["seed"]):r for r in rows}
    if len(rows)!=12 or index.keys()!={(m,s) for m in MODELS for s in ALL_SEEDS}:
        raise ValueError("Dört ailenin her biri için seed 42, 43 ve 44 gerekir.")
    model_summary,paired,factorial = [],[],[]
    pairs = list(combinations(MODELS,2))
    # S ve D etkileri, diğer faktör kapalı ve açıkken aynı seed içinde ölçülür.
    a,b,c,d = MODELS
    terms = {
        "yapisal_etki_cap_yokken":{b:1,a:-1},
        "yapisal_etki_cap_varken":{d:1,c:-1},
        "cap_etkisi_yapi_yokken":{c:1,a:-1},
        "cap_etkisi_yapi_varken":{d:1,b:-1},
        "yapisal_ana_etki":{b:.5,d:.5,a:-.5,c:-.5},
        "cap_ana_etki":{c:.5,d:.5,a:-.5,b:-.5},
        "yapi_x_cap_etkilesimi":{d:1,c:-1,b:-1,a:1},
    }
    for metric in METRICS:
        scale,unit = (1,"kutu") if metric=="fp" else (100,"yüzde puan")
        for model in MODELS:
            values = [index[model,s][metric] for s in ALL_SEEDS]
            model_summary.append({"model":model,"olcut":metric,"n":3,"ortalama":mean(values),"ornek_ss":stdev(values)})
        for left,right in pairs:
            values = [scale*(index[right,s][metric]-index[left,s][metric]) for s in ALL_SEEDS]
            paired.append({"karsilastirma":f"{right} - {left}","olcut":metric,"birim":unit,**contrast_row(values)})
        for term,coefficients in terms.items():
            values = [scale*sum(v*index[m,s][metric] for m,v in coefficients.items()) for s in ALL_SEEDS]
            factorial.append({"kontrast":term,"olcut":metric,"birim":unit,**contrast_row(values)})
    return model_summary,paired,factorial


def contrast_row(values):
    return {**{f"seed_{s}":v for s,v in zip(ALL_SEEDS,values,strict=True)},
            "ortalama":mean(values),"ornek_ss":stdev(values)}


def validate_score(score,matched,positives):
    tp = sum(matched.values())
    fp = score["fp"]
    n = len(positives)
    denominator = sum(1+2*r["S"] for r in positives.values())
    weighted = sum(1+2*r["S"] for k,r in positives.items() if matched[k])/denominator
    expected = {"tp":tp,"fn":n-tp,"precision":tp/(tp+fp) if tp+fp else 0.,
                "recall":tp/n,"f1":2*tp/(n+tp+fp),"weighted_recall":weighted}
    if matched.keys()!=positives.keys() or any(not np.isclose(score[k],v,rtol=0,atol=1e-12) for k,v in expected.items()):
        raise ValueError("Tespit kaydı ve doğrulama ölçütleri uyuşmuyor.")
    return {**score,**thin_recall(positives,matched)}


def archived_standard_and_lambda(positives):
    ordered,_,historical = historical_inputs()
    assert ordered==load_json(CONFIDENCE_ARCHIVE/"validation_rows.json")
    expected = {(r["model"],r["seed"]):r for r in historical["by_seed"]}
    checks = load_json(CONFIDENCE_ARCHIVE/"capture_checks.json")
    archive = CONFIDENCE_ARCHIVE/"predictions"
    result = []
    for score in checks:
        key = (score["model"],score["seed"])
        reference = expected[key]
        assert score["onceki_dogrulama_ile_eslesti"] and (score["confidence"],score["iou"])==(FIXED_CONF,IOU)
        path = archive/f"{key[0]}_{key[1]}.npz"
        assert sha256(path)==load_json(path.with_suffix(".json"))["npz_sha256"]
        with np.load(path) as data:
            confidence,tp = data["confidence"],data["tp"]
            found = data["image"][tp & (confidence>=FIXED_CONF)]
        assert len(found)==len(set(found.tolist()))
        hit = {k:False for k in positives}
        for index in found:
            hit[ordered[index]["goruntu"]] = True
        fixed = threshold_metrics(confidence,tp,len(positives),FIXED_CONF)
        assert all(np.isclose(v,score[k],rtol=0,atol=1e-12) for k,v in fixed.items())
        assert all(np.isclose(reference[k],score[k],rtol=0,atol=1e-12) for k in
                   ("map50_95","precision","recall","f1","weighted_recall"))
        result.append(result_row(*key,validate_score(score,hit,positives),"doğrulanmış arşiv"))
    assert len(result)==6
    return result


def result_row(model,seed,score,source):
    return {"model":model,"seed":seed,**{key:score[key] for key in (*METRICS,"tp","fn","thin_n","thin_tp")},
            "kaynak":source}


def read_archived(folder,audit,positives,model,seed):
    result = load_json(folder/"sonuclar.json")
    score = result["metrics"]
    assert all(result["checkpoint"][key]==audit[key] for key in ("best_sha256","results_sha256","args_sha256"))
    assert score["varyant"]==model
    assert (score["seed"],score["split"],score["validation_images"],score["validation_objects"])==(seed,"val",826,708)
    assert (score["confidence"],score["iou"],result["ortak_agirlik"])==(FIXED_CONF,IOU,"1 + 2S")
    assert all(isfinite(score[k]) and 0<=score[k]<=1 for k in METRICS if k!="fp")
    assert type(score["fp"]) is int and score["fp"]>=0
    detail = folder/"nesne_tespitleri.csv"
    if "tespit_csv_sha256" in result:
        assert sha256(detail)==result["tespit_csv_sha256"]
    with detail.open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    found = {r["goruntu"]:{"True":True,"False":False}[r["tespit"]] for r in rows}
    assert len(rows)==len(found)==708 and found.keys()==positives.keys()
    for row in rows:
        original = positives[row["goruntu"]]
        assert row["kaynak"]==original["kaynak"]
        assert float(row["S"])==original["S"] and float(row["cap_piksel"])==original["cap_piksel"]
    recomputed = validate_score(score,found,positives)
    assert all(recomputed[k]==score[k] for k in ("thin_n","thin_tp","thin_fn","thin_recall"))
    return result_row(model,seed,recomputed,"doğrulanmış çap kaydı")


RETRY_DELAYS = (.25,.5,1.,2.,4.)


def retry_locked(operation):
    for delay in (*RETRY_DELAYS,None):
        try:
            return operation()
        except OSError as error:
            if delay is None or not (isinstance(error,PermissionError) or getattr(error,"winerror",None) in (5,32,33)):
                raise
            sleep(delay)


def verified_result(folder,audit,positives,model,seed):
    try:
        return retry_locked(lambda:read_archived(folder,audit,positives,model,seed))
    except (AssertionError,KeyError,OSError,ValueError) as error:
        raise RuntimeError(f"Sonuç doğrulanamadı ve olduğu gibi bırakıldı: {folder}") from error


def publish_result(staging,folder,audit,positives,model,seed):
    verified_result(staging,audit,positives,model,seed)

    def publish():
        if not folder.exists():
            staging.rename(folder)

    try:
        retry_locked(publish)
    except OSError as error:
        if not folder.exists():
            raise RuntimeError(f"Yayınlama durdu. Doğrulanmış sonuç sonraki çalıştırma için korundu: {staging}") from error
    return verified_result(folder,audit,positives,model,seed)


def recover_staging(folder,audit,positives,model,seed):
    # Önceki isim düzenindeki tamamlanmış kayıtlar da okunabilir.
    for staging in sorted(folder.parent.glob("validation-*")):
        if not all((staging/name).is_file() for name in ("sonuclar.json","nesne_tespitleri.csv")):
            continue
        try:
            score = retry_locked(lambda:load_json(staging/"sonuclar.json"))["metrics"]
        except (KeyError,ValueError):
            # JSON yazımı bitmemiş; dizini yerinde bırak.
            continue
        if (score.get("varyant"),score.get("seed"))==(model,seed):
            row = publish_result(staging,folder,audit,positives,model,seed)
            print(f"{model} seed {seed} · geçici kayıt kurtarıldı",flush=True)
            return row
    return None


def evaluate_run(folder,run,audit,positives,model,seed):
    if folder.exists():
        row = verified_result(folder,audit,positives,model,seed)
        print(f"{model} seed {seed} · mevcut değerlendirme doğrulandı",flush=True)
        return row
    folder.parent.mkdir(parents=True,exist_ok=True)
    recovered = recover_staging(folder,audit,positives,model,seed)
    if recovered is not None:
        return recovered
    cache = DATA/"labels/val.cache"
    unchanged = sha256(cache)
    # Ultralytics çalışma dizini ayrı. Sonuçların geçici konumu hata halinde silinmez.
    with TemporaryDirectory(prefix="retina-val-artifacts-",ignore_cleanup_errors=True) as directory:
        score,found = evaluate(run,f"{model}_{seed}",positives,output=Path(directory))
    assert sha256(cache)==unchanged and (score["confidence"],score["iou"])==(FIXED_CONF,IOU)
    metrics = {"varyant":model,"seed":seed,"split":"val","rol":"geliştirme","validation_images":826,
               "validation_objects":708,**validate_score(score,found,positives)}
    staging = Path(mkdtemp(prefix=f"validation-{model}-{seed}-",dir=folder.parent))
    detail = [{"goruntu":k,"kaynak":r["kaynak"],"S":r["S"],"cap_piksel":r["cap_piksel"],"tespit":found[k]}
              for k,r in positives.items()]
    csv_path = staging/"nesne_tespitleri.csv"
    retry_locked(lambda:write_csv(csv_path,detail,list(detail[0])))
    retry_locked(lambda:write_json(staging/"sonuclar.json",{"metrics":metrics,"checkpoint":audit,
                 "ortak_agirlik":"1 + 2S","tespit_csv_sha256":sha256(csv_path)}))
    publish_result(staging,folder,audit,positives,model,seed)
    print(f"{model} seed {seed} · doğrulama çıkarımı kaydedildi",flush=True)
    return result_row(model,seed,metrics,"geliştirme doğrulaması yeniden çıkarımı")


def ready_runs():
    ready,missing = [],[]
    for model in VARIANTS:
        for seed in SEEDS:
            plan,weights = repeat_plan(model,seed)
            check_manifest(preparation_path(model,seed),model,plan,weights)
            run = repeat_path(model,seed)
            needed = ("weights/best.pt","experiment.json","weights.json","weights.csv","results.csv","args.yaml")
            if not all((run/file).is_file() for file in needed) or len(loss_rows(run))!=50:
                missing.append(f"{model}/seed_{seed}")
                continue
            check_manifest(run,model,plan,weights)
            ready.append((model,seed,run))
    return ready,missing


def output_report(rows,audit):
    summaries,paired,factors = summarize(rows)
    for filename,items in (("seed_sonuclari.csv",rows),("model_ozetleri.csv",summaries),
                           ("eslesmis_farklar.csv",paired),("faktor_etkileri.csv",factors)):
        write_csv(DEST/filename,items,list(items[0]))
    write_json(DEST/"sonuclar.json",{"split":"val","rol":"geliştirme","seedler":ALL_SEEDS,"parca":826,
               "pozitif":708,"negatif":118,"ince_n":258,"ince_aralik":"7 ≤ çap < 12 px","guven":FIXED_CONF,
               "iou":IOU,"ortak_agirlik":"1 + 2S","sample_std_ddof":1,"seed_sonuclari":rows,
               "ozet":summaries,"eslesmis":paired,"faktorler":factors,"yeni_cap_checkpoint_denetimleri":audit})
    lines = ["# Üç seed ile damar çapı ağırlıklandırma · geliştirme sonuçları","",
             "Dört model ailesi aynı 826 doğrulama parçasında karşılaştırıldı. Güven ≥0,25 ve IoU ≥0,50. "
             "Yapısal ağırlıklı Recall için ortak 1 + 2S kullanıldı. İnce damar bandı 7 ≤ çap <12 pikseldir. "
             "Sonuçlar geliştirme doğrulamasına aittir. Üç seed’in örnek standart sapması raporlandı.","",
             "| Ölçüt | Standart | λ=8 | Yalnız çap | Yapısal önem × çap |",
             "|---|---:|---:|---:|---:|"]
    for metric in METRICS:
        group = [r for r in summaries if r["olcut"]==metric]
        scale,suffix = (1,"") if metric=="fp" else (100,"%")
        metrics = [f"{r['ortalama']*scale:.3f} ± {r['ornek_ss']*scale:.3f}{suffix}".replace(".",",") for r in group]
        lines.append(f"| {METRIC_LABELS[metric]} | "+" | ".join(metrics)+" |")
    lines += ["","## Ayrı etkiler ve etkileşim","",
              "Ana etki diğer faktörün iki düzeyi üzerindeki ortalama eşleştirilmiş farktır. Etkileşim, çap eklemenin "
              "λ=8 altındaki etkisi ile standart modeldeki etkisinin farkıdır. FP’nin pozitif işareti daha fazla hatalı kutu demektir. "
              "Üç seed ile ölçülen farklar betimseldir.","",
              "| Ölçüt | Yapısal ana etki | Çap ana etkisi | Etkileşim | Birim |",
              "|---|---:|---:|---:|---|"]
    for metric in METRICS:
        values = [r for r in factors if r["olcut"]==metric and r["kontrast"] in
                  ("yapisal_ana_etki","cap_ana_etki","yapi_x_cap_etkilesimi")]
        fields = " | ".join(f"{r['ortalama']:+.3f} ± {r['ornek_ss']:.3f}".replace(".",",") for r in values)
        lines.append(f"| {METRIC_LABELS[metric]} | {fields} | {values[0]['birim']} |")
    lines += ["","[Her seed](seed_sonuclari.csv) · [Eşleştirilmiş farklar](eslesmis_farklar.csv) · "
              "[Tüm faktör kontrastları](faktor_etkileri.csv) · [JSON kayıt](sonuclar.json)",""]
    (DEST/"rapor.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate",action="store_true",help="Dört koşu 50 epoch tamamlanınca doğrulamayı çalıştır.")
    args = parser.parse_args()
    positives = validation_data()
    rows = archived_standard_and_lambda(positives)
    ready,missing = ready_runs()
    print(f"Önceki standart/λ=8 doğrulama kayıtları · {len(rows)}/6; yeni tamamlanan koşular · {len(ready)}/4")
    if missing:
        print("Bekleyen koşular · "+", ".join(missing))
        if args.evaluate:
            parser.error("Ortak değerlendirme için dört tekrar koşusu da bitmeli.")
    if not args.evaluate:
        return
    reproduction,baseline = experiment_inputs()
    reference = loss_rows(BASELINE/"main")
    audit = {}
    for model,seed,run in [*((m,42,training_path(m)) for m in VARIANTS),*ready]:
        _,fact = provenance(run,baseline,reference,reproduction["initial_sha256"],seed=seed,allow_resume=True)
        audit[f"{model}/seed_{seed}"] = fact
        if seed==42:
            plan,weights = plan_experiment(model)
            check_manifest(run,model,plan,weights)
            rows.append(read_archived(OUTPUT/"evaluation"/model/"seed_42",fact,positives,model,seed))
        else:
            rows.append(evaluate_run(DEST/model/f"seed_{seed}",run,fact,positives,model,seed))
    output_report(rows,audit)
    print(DEST)


if __name__=="__main__":
    main()
