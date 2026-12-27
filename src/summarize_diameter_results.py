"""Çap ağırlıklı ve arşivli seed 42 modellerini aynı geliştirme protokolünde karşılaştırır."""

import argparse
import csv
import hashlib
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from diameter_yolo_weights import is_thin
from evaluate_diameter_yolo import validation_data
from evaluate_lambda_optimization import CUTOFF, MODEL_RUNS, OUTPUT as HISTORICAL
from generate_gaps import write_csv, write_json
from train_baseline_yolo26 import load_json, sha256
from train_diameter_yolo import OUTPUT, SEED, VARIANTS, training_path


ROOT = OUTPUT/"evaluation"/"karsilastirma_seed_42"
PROJECT = Path(__file__).resolve().parents[1]
MODELS = {"standart":"Standart YOLO", "lambda_8":"λ=8 yapısal YOLO",
          "diameter_only":"Yalnız damar çapı", "structural_diameter":"Yapısal önem + damar çapı"}
OLD_NAMES = {"standart":"Standart","lambda_8":"λ=8"}
SCORES = ("map50","map50_95","precision","recall","f1","weighted_recall")
COLORS = ("#68788b","#14787b","#a46227","#684781")
GROUPS = {"ince":"7–<12 px", "dusuk_onem":"Düşük önem", "yuksek_onem":"Yüksek önem",
          "normal":"Normal damar", "dallanma_yakini":"Dallanma yakını"}


def table(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def flags(rows,column,positives):
    result = {r["goruntu"]:{"True":True,"False":False}[r[column]] for r in rows}
    assert len(result)==len(rows)==len(positives) and result.keys()==positives.keys()
    return result


def read_results(positives):
    history = load_json(HISTORICAL/"sonuclar.json")
    assert (history["validation_images"],history["validation_objects"])==(826,708)
    old_table = {r["model"]:r for r in history["models"]}
    old_hits = table(HISTORICAL/"nesne_tespitleri.csv")
    provenance, summaries, matches = {},[],{}
    for key,label in MODELS.items():
        if key in OLD_NAMES:
            old = OLD_NAMES[key]
            score,audit = old_table[old],history["audit"][old]
            matches[key] = flags(old_hits,old,positives)
            location = MODEL_RUNS[old][0]
        else:
            folder = OUTPUT/"evaluation"/key/f"seed_{SEED}"
            result = load_json(folder/"sonuclar.json")
            score,audit = result["metrics"],result["checkpoint"]
            assert score["seed"]==SEED and score["split"]=="val" and score["validation_images"]==826
            matches[key] = flags(table(folder/"nesne_tespitleri.csv"),"tespit",positives)
            location = training_path(key)
        assert audit["epochs"]==50 and audit["optimizer"]=="AdamW"
        assert audit["epoch_learning_rates_equal"] and audit["initial_lr"]==.002
        for path,digest in (("weights/best.pt","best_sha256"),("results.csv","results_sha256"),("args.yaml","args_sha256")):
            assert sha256(location/path)==audit[digest]
        assert (score["confidence"],score["iou"])==(.25,.50)
        hit = matches[key]
        tp,fp,fn = (score[k] for k in ("tp","fp","fn"))
        assert sum(hit.values())==tp and tp+fn==708
        denominator = sum(1+2*r["S"] for r in positives.values())
        weighted = sum(1+2*r["S"] for img,r in positives.items() if hit[img])/denominator
        expected = [tp/(tp+fp),tp/708,2*tp/(708+tp+fp),weighted]
        assert np.allclose(expected,[score[k] for k in SCORES[2:]],rtol=0,atol=1e-12)
        summaries.append({"model":key,"ad":label,"seed":SEED,"parca":826,"pozitif":708,
                           **{m:score[m] for m in (*SCORES,"tp","fp","fn")},
                           "en_iyi_epoch":audit["best_epoch"],"egitim_s":audit["training_seconds"],
                           "kaynak":"seed 42 doğrulama arşivi" if key in OLD_NAMES else "mevcut çap değerlendirme betiği"})
        provenance[key] = audit
    return summaries,matches,provenance


def subgroup_and_changes(positives,matches):
    members = {"ince":[k for k,r in positives.items() if is_thin(r["cap_piksel"])],
               "dusuk_onem":[k for k,r in positives.items() if r["S"]<CUTOFF],
               "yuksek_onem":[k for k,r in positives.items() if r["S"]>=CUTOFF],
               **{g:[k for k,r in positives.items() if r["tur"]==g] for g in ("normal","dallanma_yakini")}}
    assert list(map(len,members.values()))==[258,528,180,354,354]
    groups,changes,detail = [],[],[]
    previous_union = {key for key in positives if not matches["standart"][key] or not matches["lambda_8"][key]}
    previous_shared = {key for key in positives if not matches["standart"][key] and not matches["lambda_8"][key]}
    for model,hit in matches.items():
        for group,keys in members.items():
            tp = sum(hit[key] for key in keys)
            groups.append({"model":model,"grup":group,"n":len(keys),"tp":tp,"fn":len(keys)-tp,"recall":tp/len(keys)})
        if model in OLD_NAMES:
            continue
        for old in OLD_NAMES:
            ref = matches[old]
            recovered = sorted(key for key in positives if not ref[key] and hit[key])
            lost = sorted(key for key in positives if ref[key] and not hit[key])
            changes.append({"model":model,"referans":old,"onceki_fn":sum(not v for v in ref.values()),
                            "kurtarilan":len(recovered),"eski_kacirma_suruyor":sum(not ref[k] and not hit[k] for k in positives),
                            "yeni_fn":len(lost),"net_tp_farki":len(recovered)-len(lost),
                            "iki_eski_modelin_kacirdigi_n":len(previous_shared),
                            "iki_eski_modelin_kacirdigi_bulunan":sum(hit[k] for k in previous_shared),
                            "en_az_bir_eski_modelin_kacirdigi_n":len(previous_union),
                            "en_az_bir_eski_modelin_kacirdigi_bulunan":sum(hit[k] for k in previous_union)})
    all_cases = sorted(previous_union | {k for k in positives if any(not r[k] for r in matches.values())})
    for key in all_cases:
        row = positives[key]
        detail.append({"goruntu":key,"kaynak":row["kaynak"],"tur":row["tur"],"boyut":row["boyut"],
                       "cap_px":row["cap_piksel"],"S":row["S"],"ince":is_thin(row["cap_piksel"]),
                       "eski_ortak_kacirma":key in previous_shared,
                       **{model:hit[key] for model,hit in matches.items()}})
    return groups,changes,detail


def chart(path,summaries,groups,changes):
    fig,axes = plt.subplots(2,2,figsize=(12,8),layout="constrained")
    labels = ["Standart","λ=8","Çap","Önem × çap"]
    for ax,key,title,base in ((axes[0,0],"map50_95","mAP50–95 (%)",80),
                             (axes[0,1],"f1","F1 (%) · güven 0,25",96)):
        bars = ax.bar(labels,[100*r[key] for r in summaries],color=COLORS)
        ax.set(title=title,ylim=(base,max(100*r[key] for r in summaries)+.7))
        ax.bar_label(bars,fmt="%.4f" if key=="map50_95" else "%.2f",padding=3,fontsize=8)
    ax = axes[1,0]
    x = np.arange(len(GROUPS))
    for i,(model,label) in enumerate(zip(MODELS,labels,strict=True)):
        metrics = {r["grup"]:100*r["recall"] for r in groups if r["model"]==model}
        ax.bar(x+(i-1.5)*.19,[metrics[g] for g in GROUPS],.19,color=COLORS[i],label=label)
    ax.set(xticks=x,xticklabels=list(GROUPS.values()),ylim=(90,101),title="Alt gruplarda Recall (%)")
    ax.tick_params(axis="x",rotation=15)
    ax.legend(ncol=2,fontsize=8)
    ax = axes[1,1]
    show = [r for r in changes if r["referans"]=="lambda_8"]
    x = np.arange(len(show))
    ax.bar(x-.18,[r["kurtarilan"] for r in show],.36,label="Önceden kaçırılıp bulunan",color="#2a8378")
    ax.bar(x+.18,[r["yeni_fn"] for r in show],.36,label="Yeni kaçırılan",color="#b45a45")
    ax.set(xticks=x,xticklabels=labels[2:],title="λ=8’e göre eşleştirilmiş değişim",ylabel="Parça sayısı")
    ax.legend(fontsize=8)
    fig.suptitle("Damar çapı deneyleri · geliştirme doğrulaması · seed 42")
    fig.savefig(path,dpi=300,facecolor="white")
    plt.close(fig)


def percent(value,digits=2):
    return f"{100*value:.{digits}f}".replace(".",",")


def write_report(summaries,groups,changes):
    lines = ["# Damar çapı ağırlıklandırma · eğitim sonuçları","",
             "Dört modelin seed 42 checkpoint’leri aynı **826 geliştirme doğrulama parçasında** karşılaştırıldı. "
             "Kümede 708 pozitif ve 118 negatif parça bulunuyordu. Standart ve λ=8 sonuçları doğrulanmış arşivden "
             "alındı. İki yeni checkpoint mevcut değerlendirme betiğiyle çalıştırıldı. Resmî FIVES test kümesi "
             "kullanılmadı ve yeni eğitim başlatılmadı.","",
             "Precision, Recall, F1, TP, FP ve FN için güven ≥0,25 ve IoU ≥0,50 kullanıldı. mAP için standart "
             "Ultralytics protokolü kullanıldı. Yapısal ağırlıklı Recall bütün modeller için ortak 1 + 2S ile "
             "hesaplandı. En iyi epoch, doğrulama mAP50–95 değeriyle seçilmiş best.pt checkpoint’inin epoch’udur. "
             "Eğitim süresi kaydedilmiş son epoch zamanıdır.","",
             "| Model | mAP50 % | mAP50–95 % | Precision % | Recall % | F1 % | Ağırlıklı Recall % | TP | FP | FN | En iyi epoch | Eğitim (dk) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summaries:
        scores = " | ".join(percent(r[k],4 if k.startswith("map") else 2) for k in SCORES)
        minutes = f"{r['egitim_s']/60:.2f}".replace(".",",")
        lines.append(f"| {r['ad']} | {scores} | {r['tp']} | {r['fp']} | {r['fn']} | {r['en_iyi_epoch']} | {minutes} |")
    lines += ["","## Alt gruplarda Recall","",
              "İnce damar bandı 7 ≤ çap < 12 pikseldir. Yüksek yapısal önem grubu S ≥0,32336, düşük önem grubu "
              "S <0,32336 olarak tanımlandı. Hücreler doğru tespit / gerçek nesne sayısı ve Recall gösterir.","",
              "| Model | "+" | ".join(GROUPS.values())+" |","|---|"+"---:|"*len(GROUPS)]
    for key,label in MODELS.items():
        blocks = [f"{r['tp']}/{r['n']} (%{percent(r['recall'])})" for r in groups if r["model"]==key]
        lines.append(f"| {label} | "+" | ".join(blocks)+" |")
    lines += ["","## Önceden kaçırılan örneklerde değişim","",
              "Pozitif parçalar dosya kimliğine göre eşleştirildi. Yeni FN, eski referans modelin bulduğu fakat yeni "
              "modelin kaçırdığı kopukluktur.","",
              "| Yeni model | Referans | Eski FN | Eski FN içinden bulunan | Hâlâ kaçırılan | Yeni FN | Net TP farkı |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for r in changes:
        counts = " | ".join(str(r[k]) for k in ("onceki_fn","kurtarilan","eski_kacirma_suruyor","yeni_fn","net_tp_farki"))
        lines.append(f"| {MODELS[r['model']]} | {MODELS[r['referans']]} | {counts} |")
    c = [r for r in changes if r["referans"]=="lambda_8"]
    lines += ["",f"İki eski modelin ortak kaçırdığı {c[0]['iki_eski_modelin_kacirdigi_n']} parçanın "
              f"{c[0]['iki_eski_modelin_kacirdigi_bulunan']} tanesini yalnız çap, "
              f"{c[1]['iki_eski_modelin_kacirdigi_bulunan']} tanesini önem + çap modeli buldu. "
              "Parça kimlikleri ve dört modelin tespit durumu vaka tablosundadır.","",
              "## Yorum",""]
    lookup = {r["model"]:r for r in summaries}
    metrics = {k:max(summaries,key=lambda r:r[k]) for k in ("map50_95","f1","weighted_recall")}
    lines.append(f"En yüksek mAP50–95, {metrics['map50_95']['ad']} modelinde %{percent(metrics['map50_95']['map50_95'],4)}. "
                 f"En yüksek F1, {metrics['f1']['ad']} modelinde %{percent(metrics['f1']['f1'])}. En yüksek "
                 f"ağırlıklı Recall, {metrics['weighted_recall']['ad']} modelinde %{percent(metrics['weighted_recall']['weighted_recall'])}.")
    lines.append("")
    old_thin = next(r["tp"] for r in groups if (r["model"],r["grup"])==("lambda_8","ince"))
    for key,label in MODELS.items():
        if key not in OLD_NAMES:
            thin = next(r["tp"] for r in groups if (r["model"],r["grup"])==(key,"ince"))
            gap = 100*(lookup[key]["map50_95"]-lookup["lambda_8"]["map50_95"])
            formatted_gap = f"{gap:+.4f}".replace(".",",")
            lines.append(f"- {label}, önceki λ=8’e göre ince damarda {thin-old_thin:+d} doğru tespit, "
                         f"mAP50–95’te {formatted_gap} yüzde puan ve "
                         f"FP’de {lookup[key]['fp']-lookup['lambda_8']['fp']:+d} fark verdi.")
    lines += ["","Yalnız çap ile önceki λ=8 arasındaki mAP50–95 farkı 0,004 yüzde puandan küçük. Dört model de "
              "yüksek önem grubundaki 180 örneğin tamamını tespit etti.","",
              "Bu deney doğrulama hata analizinden türetildi ve **tek seed** ile değerlendirildi. Bulgular geliştirme "
              "sonucudur. Bağımsız genelleme ve seed’ler arası tekrarlanabilirlik için çıkarım yapılamaz.","",
              "[Dört model tablosu](performans.csv) · [Alt gruplar](alt_gruplar.csv) · "
              "[Eşleştirilmiş değişimler](eslesmis_degisimler.csv) · [Vaka dökümü](kacirma_vakalari.csv) · "
              "[Karşılaştırma grafiği](karsilastirma.png) · [Teknik JSON](sonuclar.json)",""]
    (ROOT/"rapor.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    positives = validation_data()
    summaries,matches,audit = read_results(positives)
    groups,changes,detail = subgroup_and_changes(positives,matches)
    ROOT.mkdir(parents=True,exist_ok=False)
    for name,items in (("performans.csv",summaries),("alt_gruplar.csv",groups),("eslesmis_degisimler.csv",changes),
                       ("kacirma_vakalari.csv",detail)):
        write_csv(ROOT/name,items,list(items[0]))
    write_json(ROOT/"sonuclar.json",{"seed":SEED,"split":"val","rol":"geliştirme","parca":826,"pozitif":708,
               "negatif":118,"guven":.25,"iou":.50,"yuksek_onem_esigi":CUTOFF,"ortak_agirlik":"1 + 2S",
               "performans":summaries,"alt_gruplar":groups,"degisimler":changes,"checkpoint_denetimleri":audit,
               "yeni_egitim":False,"resmi_test":False})
    chart(ROOT/"karsilastirma.png",summaries,groups,changes)
    write_report(summaries,groups,changes)
    print(ROOT)


def archive():
    output = PROJECT/"Retina_Damar_Capi_Egitim_Sonuclari.zip"
    if output.exists():
        raise FileExistsError(output)
    paths = sorted(p for p in ROOT.iterdir() if p.is_file())
    for model in VARIANTS:
        out = OUTPUT/"evaluation"/model/f"seed_{SEED}"
        paths.extend(out/name for name in ("sonuclar.json","performans.csv","nesne_tespitleri.csv"))
        run = training_path(model)
        paths.extend(run/name for name in ("args.yaml","results.csv","results.png","experiment.json"))
    paths.extend(HISTORICAL/name for name in ("sonuclar.json","performans.csv","nesne_tespitleri.csv"))
    paths.extend(OUTPUT/name for name in ("agirlik_dagilimi.csv","agirlik_dagilimi.png","teknik_testler.json","teknik_testler.txt"))
    paths.extend(PROJECT/"src"/name for name in ("summarize_diameter_results.py","evaluate_diameter_yolo.py",
                 "diameter_yolo_weights.py","train_diameter_yolo.py","evaluate_lambda_optimization.py",
                 "structural_yolo_loss.py","test_diameter_yolo.py"))
    paths.append(PROJECT/"requirements.txt")
    index = """# Retina damar çapı eğitim sonuçları · içindekiler

Arşiv dört seed 42 modelinin geliştirme doğrulaması karşılaştırmasını içerir.

| Bölüm | İçerik |
|---|---|
| [Türkçe rapor](runs/final_improvement/diameter_weighting/evaluation/karsilastirma_seed_42/rapor.md) | Dört modelin performansı, ince damar, yapısal önem ve dallanma yakını alt grupları, eski kaçırmalar ve sınırlılıklar. |
| [Karşılaştırma grafiği](runs/final_improvement/diameter_weighting/evaluation/karsilastirma_seed_42/karsilastirma.png) · [Teknik JSON](runs/final_improvement/diameter_weighting/evaluation/karsilastirma_seed_42/sonuclar.json) | Performans, alt grup ölçümleri, eşleştirilmiş vaka değişimleri ve checkpoint denetimleri. CSV dökümleri aynı klasördedir. |
| [Çap modeli](runs/final_improvement/diameter_weighting/evaluation/diameter_only/seed_42/sonuclar.json) · [Önem × çap modeli](runs/final_improvement/diameter_weighting/evaluation/structural_diameter/seed_42/sonuclar.json) | Mevcut değerlendirme betiğinin sonuçları ve parça bazlı tespit kayıtları. Eğitim grafikleri, epoch tabloları ve ayarlar training dizinindedir. |
| [Önceki doğrulama arşivi](runs/lambda_optimization/sonuclar.json) | Standart ve önceki λ=8 modelinin kullanılmasına temel olan doğrulanmış kayıtlar. |
| [Ağırlık dağılımı](runs/final_improvement/diameter_weighting/agirlik_dagilimi.png) · [Teknik test günlüğü](runs/final_improvement/diameter_weighting/teknik_testler.txt) | Önceki hazırlık aşamasının model eğitiminden bağımsız kontrolleri. |
| [Karşılaştırma betiği](src/summarize_diameter_results.py) · [Değerlendirme betiği](src/evaluate_diameter_yolo.py) | Kullanılan Python kodları ve bağımlılık kaydı. |

Ham FIVES, sanal ortam ve model checkpoint’leri arşiv dışında tutuldu. Yeni metinler UTF-8 kodlandı ve arşivden yeniden okunarak doğrulandı.
"""
    allowed = {".md",".csv",".json",".png",".py",".yaml",".txt"}
    expected = {p.relative_to(PROJECT).as_posix():sha256(p) for p in paths}
    assert len(expected)==len(paths) and all(p.suffix in allowed for p in paths)
    expected["ICINDEKILER.md"] = hashlib.sha256(index.encode("utf-8")).hexdigest()
    with TemporaryDirectory(prefix=".diameter_results_",dir=PROJECT) as staging:
        candidate = Path(staging)/output.name
        with ZipFile(candidate,"x",compression=ZIP_DEFLATED,compresslevel=6) as z:
            z.writestr("ICINDEKILER.md",index.encode("utf-8"))
            for p in paths:
                z.write(p,p.relative_to(PROJECT).as_posix())
        with ZipFile(candidate) as z:
            names = set(z.namelist())
            assert len(z.namelist())==len(expected) and names==set(expected) and z.testzip() is None
            for name,digest in expected.items():
                raw = z.read(name)
                assert hashlib.sha256(raw).hexdigest()==digest,name
                if name.endswith(".md"):
                    decoded = raw.decode("utf-8",errors="strict")
                    assert "?" not in decoded and "\ufffd" not in decoded
                    assert all(char in decoded for char in "çğıöşü")
                    for rel in re.findall(r"\]\(([^)]+)\)",decoded):
                        assert (Path(name).parent/rel).as_posix() in names,(name,rel)
                elif name.endswith(".png"):
                    with Image.open(PROJECT/name) as image:
                        image.verify()
        candidate.rename(output)
    print(f"{output} · {len(expected)} dosya · {output.stat().st_size} bayt · {sha256(output)}")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",action="store_true",help="Yazılmış tabloları ve raporu arşivle.")
    if parser.parse_args().archive:
        archive()
    else:
        main()
