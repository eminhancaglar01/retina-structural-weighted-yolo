"""Beş ailenin sabit FIVES test sonuçlarını raporlar ve arşivler."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
import posixpath
import re
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from analyze_final_family_test import GROUPS, METRICS, metric_scale
from capture_final_family_test import ALL_SEEDS, FAMILIES, PROJECT_ROOT, ROOT
from evaluate_diameter_repeats import LABELS
from evaluate_random_weight_control import CONTROL
from train_baseline_yolo26 import load_json, sha256


NAMES = {**LABELS,CONTROL:"Rastgele λ=8"}
SHORT = ("Standart","λ=8","Yalnız çap","Önem × çap","Rastgele λ=8")
COLORS = ("#607488","#16796e","#ad672d","#77478b","#424245")
TITLES = {"map50":"mAP50","map50_95":"mAP50–95","precision":"Precision","recall":"Recall","f1":"F1",
          "weighted_recall":"Yapısal ağırlıklı Recall","tp":"TP","fp":"FP","fn":"FN",**GROUPS}
PRIMARY = ("map50_95","thin_recall")
FOCUS = (("random_lambda_8","lambda_8"),("standart","diameter_only"),("lambda_8","diameter_only"),
         ("diameter_only","structural_diameter"))


def fmt(x,places=3):
    return f"{x:.{places}f}".replace(".",",")


def interval(result,left,right,metric,seed="ortalama"):
    for row in result["bootstrap"]:
        if (row["olcut"],row["seed"])!=(metric,seed):
            continue
        if (row["referans"],row["model"])==(left,right):
            return row["fark"],row["ga95_alt"],row["ga95_ust"]
        if (row["referans"],row["model"])==(right,left):
            return -row["fark"],-row["ga95_ust"],-row["ga95_alt"]
    raise KeyError((left,right,metric,seed))


def plots(result):
    fig,axes = plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    for metric,ax in zip(PRIMARY,axes,strict=True):
        for model,label,color in zip(FAMILIES,SHORT,COLORS,strict=True):
            values = sorted((r for r in result["seed_sonuclari"] if r["model"]==model),key=lambda r:r["seed"])
            ax.plot(ALL_SEEDS,[100*r[metric] for r in values],"o-",label=label,color=color)
        ax.set(title=TITLES[metric],xlabel="Eğitim seed’i",ylabel="%",xticks=ALL_SEEDS)
        ax.grid(alpha=.22)
    axes[1].legend(ncol=2,fontsize=8)
    fig.suptitle("Birincil genel ölçüt ve hedeflenen alt grup · aynı FIVES test parçaları")
    fig.savefig(ROOT/"birincil_olcutler.png",dpi=285)
    plt.close(fig)

    fig,axes = plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    y = np.arange(len(FOCUS))
    labels = [f"{SHORT[FAMILIES.index(b)]} − {SHORT[FAMILIES.index(a)]}" for a,b in FOCUS]
    for metric,ax in zip(PRIMARY,axes,strict=True):
        for pos,(left,right) in enumerate(FOCUS):
            value,lo,hi = interval(result,left,right,metric)
            ax.hlines(pos,lo,hi,color="#208278",linewidth=2)
            ax.scatter(value,pos,color="#253540",zorder=3)
        ax.axvline(0,linestyle="--",color="#626369")
        ax.set(title=TITLES[metric],xlabel="Fark (yüzde puan)",yticks=y,yticklabels=labels if ax is axes[0] else [])
        ax.invert_yaxis()
    fig.suptitle("Üç seed ortalaması için kaynak kümeli eşleştirilmiş %95 güven aralığı")
    fig.savefig(ROOT/"birincil_farklar_ga.png",dpi=285)
    plt.close(fig)

    fig,ax = plt.subplots(figsize=(12,4.6),layout="constrained")
    by_group = {(r["model"],r["olcut"]):r for r in result["aile_ozetleri"]}
    x = np.arange(len(GROUPS))
    for i,(model,label,color) in enumerate(zip(FAMILIES,SHORT,COLORS,strict=True)):
        ax.scatter(x+(i-2)*.15,[100*by_group[model,g]["ortalama"] for g in GROUPS],label=label,color=color)
    ax.set(title="Alt gruplarda üç seed ortalama Recall",ylabel="Recall (%)",xticks=x,xticklabels=GROUPS.values())
    ax.legend(ncol=5,fontsize=8)
    ax.grid(alpha=.18)
    fig.savefig(ROOT/"alt_grup_recall.png",dpi=285)
    plt.close(fig)


def report(result):
    lookup = {(r["model"],r["olcut"]):r for r in result["aile_ozetleri"]}
    main_metrics = METRICS[:9]
    geom = result["koordinat_denetimi"]
    mismatches = sum(len(r["tile_match_differences"]) for r in geom.values())
    lines = ["# Beş YOLO26n ailesi · nihai FIVES test değerlendirmesi","",
             "Beş aile seed 42, 43 ve 44 üzerinden, mevcut 200 resmî FIVES kaynağından türetilmiş aynı "
             "**1.400 parça** üzerinde karşılaştırıldı. 1.200 parça pozitif ve 200 parça negatifti. "
             "**Bu FIVES test kümesi önceki proje aşamasında standart ve λ=8 tespit ve onarım değerlendirmesinde kullanılmıştı.** "
             "Bu çalışma mevcut sabit test kümesini genişletilmiş model karşılaştırması için yeniden kullanır.","",
             "Altı doğrulanmış standart ve λ=8 sonucu veri, checkpoint ve metrik kayıtları eşleştiği için yeniden kullanıldı. "
             "Diğer dokuz checkpoint değerlendirildi. Güven ≥0,25 ve IoU ≥0,50, mAP için standart Ultralytics protokolü "
             "ve aday tabanı 0,001. Ağırlıklı Recall ortak gerçek 1 + 2S ile hesaplandı. "
             "Birincil genel ölçüt **mAP50–95** ve hedeflenen alt grup ölçütü **7 ≤ çap <12 px Recall**.","",
             f"Dokuz yeni checkpoint’in parça kutuları Ultralytics’in özgün parça dönüşümüyle birebir tolerans içinde eşleşti. "
             f"Parça koordinatlarında yeniden yapılan sabit eşik IoU kontrolünde kayıtla uyuşmayan parça-koşu sayısı {mismatches}. "
             "Yeniden kullanılan seed 42 koordinat kanıtı önceki düzeltilmiş arşivde yer alır. "
             f"{result['korunan_girdiler']} girdi ve önceki çıktı SHA-256 ile yeniden doğrulandı. "
             "Onarım yeniden çalıştırılmadı. Test sonuçlarına göre eşik, model veya parametre seçimi yapılmadı.","",
             "## Üç seed ortalamaları","",
             "Oranlar yüzde, TP, FP ve FN kutu/nesne sayısıdır. Hücreler ortalama ± örnek standart sapmasını gösterir.","",
             "| Ölçüt | "+" | ".join(SHORT)+" |","|---|"+"---:|"*len(FAMILIES)]
    for metric in main_metrics:
        scale = metric_scale(metric)
        values = [lookup[m,metric] for m in FAMILIES]
        lines.append(f"| {TITLES[metric]} | "+" | ".join(f"{fmt(r['ortalama']*scale)} ± {fmt(r['ornek_ss']*scale)}" for r in values)+" |")
    lines += ["","## Alt grup Recall değerleri (%)","",
              "Yüksek önem S ≥0,32336 ve düşük önem S <0,32336. Çap ve kopukluk tipi gruplarının paydaları "
              "tüm checkpoint’lerde aynıdır.","",
              "| Grup | Pozitif / koşu | "+" | ".join(SHORT)+" |","|---|---:|"+"---:|"*len(FAMILIES)]
    for metric,label in GROUPS.items():
        n = next(r["n"] for r in result["alt_gruplar"] if r["olcut"]==metric)
        assert all(r["n"]==n for r in result["alt_gruplar"] if r["olcut"]==metric)
        values = [lookup[m,metric] for m in FAMILIES]
        lines.append(f"| {label} | {n} | "+" | ".join(f"{fmt(r['ortalama']*100)} ± {fmt(r['ornek_ss']*100)}" for r in values)+" |")
    lines += ["","## Birincil ölçütlerde eşleştirilmiş farklar","",
              "Farklar sağdaki modelin soldaki modele göre yüzde puan değişimidir. %95 aralıklar 199 "
              "kaynak kümesinden eşleştirilmiş 10.000 tekrar ve seed 42 ile hesaplandı. Aynı kaynak parçaları ve "
              "birebir aynı iki RGB görüntüsü birlikte örneklendi. Aralıklar sabit checkpoint’ler koşulunda test örneklemesini "
              "ölçer. Eğitim seed belirsizliğini kapsamaz. Seed standart sapmaları ayrıca verildi. "
              "Önceki standart–λ=8 bootstrap aralıklarının 28’i yeniden hesaplanıp doğrulandı.","",
              "| Karşılaştırma | Ölçüt | Seed 42 | Seed 43 | Seed 44 | Ort. fark | %95 GA |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for left,right in FOCUS:
        for metric in PRIMARY:
            v,lo,hi = interval(result,left,right,metric)
            ss = " | ".join(fmt(interval(result,left,right,metric,s)[0]) for s in ALL_SEEDS)
            lines.append(f"| {NAMES[right]} − {NAMES[left]} | {TITLES[metric]} | {ss} | {fmt(v)} | [{fmt(lo)}, {fmt(hi)}] |")
    lines += ["","## Olumlu ve olumsuz bulgular",""]
    for left,right in FOCUS[:3]:
        mp = interval(result,left,right,"map50_95")
        thin = interval(result,left,right,"thin_recall")
        supported = lambda z: "sıfırı kapsıyor" if z[1]<=0<=z[2] else "sıfırı kapsamıyor"
        f1 = interval(result,left,right,"f1")[0]
        fp = interval(result,left,right,"fp")[0]
        lines.append(f"- **{NAMES[right]} ile {NAMES[left]} karşılaştırması.** "
                     f"mAP50–95 farkı {fmt(mp[0])}, ince damar Recall farkı {fmt(thin[0])} yüzde puan. "
                     f"İlgili test örneklemesi aralıklarından mAP50–95 {supported(mp)}, ince damar Recall {supported(thin)}. "
                     f"F1 farkı {fmt(f1)} yüzde puan ve yanlış pozitif farkı {fmt(fp)} kutu.")
    structural_weight = interval(result,CONTROL,"lambda_8","weighted_recall")
    diameter_general = interval(result,"standart","diameter_only","recall")
    lines += ["",
              f"Gerçek yapısal ağırlıklandırmanın rastgele kontrole göre yapısal ağırlıklı Recall farkı "
              f"{fmt(structural_weight[0])} yüzde puan (%95 GA [{fmt(structural_weight[1])}, {fmt(structural_weight[2])}]). "
              f"Yalnız çap modelinin standart modele göre genel Recall farkı {fmt(diameter_general[0])} yüzde puan "
              f"(%95 GA [{fmt(diameter_general[1])}, {fmt(diameter_general[2])}]).","",
              "İlk girdi denetiminde rastgele kontrolün geçmiş ayar referansı, kayıtla aynı λ=8 referansına "
              "bağlandı. Bootstrap’ın ilk çalıştırmasındaki yeni AP dosya adı uyuşmazlığı giderildi ve "
              "hesap kayıtlı tahminlerden sürdürüldü.","",
              "Rastgele kontrol üç eğitim seed’inde tek permütasyon kullandı. Bu yüzden karşılaştırma o eşleştirme için "
              "geçerlidir. Bulgular gerçek retina maskeleri üzerindeki kontrollü tekli kopukluklarla sınırlıdır. "
              "Test verisinin daha önce kullanılması ve üç eğitim seed’i, yorumda dikkate alındı.","",
              "[Seed sonuçları](seed_sonuclari.csv) · [Alt gruplar](alt_gruplar.csv) · [Eşleştirilmiş farklar](eslesmis_farklar.csv) · "
              "[Bootstrap tabloları](bootstrap_ga.csv) · [Birincil grafik](birincil_olcutler.png) · "
              "[Güven aralığı grafiği](birincil_farklar_ga.png) · [Teknik ve sayısal JSON](sonuclar.json)",""]
    (ROOT/"rapor.md").write_text("\n".join(lines),encoding="utf-8")


INDEX = """# Retina nihai test sonuçları · içindekiler

Beş model ailesinin seed 42, 43 ve 44 sonuçları aynı FIVES test parçaları üzerinde karşılaştırıldı.

| Bölüm | İçerik |
|---|---|
| [Türkçe rapor](runs/final_family_test/rapor.md) | Yöntem, birincil ölçütler, alt gruplar, eşleştirilmiş sonuçlar ve sınırlılıklar. |
| [Seed sonuçları](runs/final_family_test/seed_sonuclari.csv) · [Aile ortalamaları](runs/final_family_test/aile_ozetleri.csv) · [Alt gruplar](runs/final_family_test/alt_gruplar.csv) | 15 checkpoint’in ölçümleri ve 7 alt grup. |
| [Eşleştirilmiş farklar](runs/final_family_test/eslesmis_farklar.csv) · [Bootstrap güven aralıkları](runs/final_family_test/bootstrap_ga.csv) | Aynı seed farkları, 199 kaynak kümeli örnekleme ve üç seed ortalamasına ait aralıklar. |
| [Birincil grafik](runs/final_family_test/birincil_olcutler.png) · [Fark grafiği](runs/final_family_test/birincil_farklar_ga.png) · [Alt grup grafiği](runs/final_family_test/alt_grup_recall.png) | Grafikler, seed değişimleri ve ölçüm dağılımları. |
| [Teknik JSON](runs/final_family_test/sonuclar.json) · [Dondurulmuş protokol](runs/final_family_test/protokol.json) | Checkpoint ve veri özetleri, koordinat dönüşümü denetimi ve eski arşivle tutarlılık. AP hesaplamasında kullanılan sayısal NPZ kayıtları da pakete dahildir. |
| [Çıkarım](src/capture_final_family_test.py) · [Ölçüm ve bootstrap](src/analyze_final_family_test.py) · [Rapor](src/report_final_family_test.py) | İlgili Python betikleri ve bağımlılık listesi. |

Ham FIVES, sanal ortam ve model ağırlıkları arşiv dışındadır. Önceki onarım dosyaları proje arşivinde korundu.
"""


def archive():
    output = PROJECT_ROOT/"Retina_Nihai_Test_Sonuclari.zip"
    if output.exists():
        raise FileExistsError(output)
    files = [p for p in ROOT.iterdir() if p.is_file() and p.name!="captured.json"]
    files += [PROJECT_ROOT/"src"/name for name in ("capture_final_family_test.py","analyze_final_family_test.py",
              "report_final_family_test.py","final_statistics.py","final_detection.py","prepare_corrected_boxes.py",
              "repair_box_coordinates.py","test_repair_box_coordinates.py")]
    files.extend(sorted((ROOT/"captures").glob("*.npz")))
    files.extend(ROOT.parent/"final_test"/f"ap_{m}_{s}.npz" for m in FAMILIES[:2] for s in ALL_SEEDS)
    files.append(ROOT.parent/"final_test_corrected"/"detection_integrity.json")
    files.append(PROJECT_ROOT/"requirements.txt")
    paths = {p.relative_to(PROJECT_ROOT).as_posix():p for p in files}
    expected = {name:sha256(p) for name,p in paths.items()}
    expected["ICINDEKILER.md"] = hashlib.sha256(INDEX.encode("utf-8")).hexdigest()
    with TemporaryDirectory(prefix=".final_family_zip_",dir=PROJECT_ROOT) as directory:
        pending = Path(directory)/output.name
        with ZipFile(pending,"x",compression=ZIP_DEFLATED,compresslevel=6) as z:
            z.writestr("ICINDEKILER.md",INDEX.encode("utf-8"))
            for name,path in sorted(paths.items()):
                z.write(path,name)
        with ZipFile(pending) as z:
            names = set(z.namelist())
            assert names==set(expected) and len(names)==len(z.namelist()) and z.testzip() is None
            for name,digest in expected.items():
                data = z.read(name)
                assert hashlib.sha256(data).hexdigest()==digest
                if name.endswith(".md"):
                    text = data.decode("utf-8",errors="strict")
                    assert "?" not in text and "\ufffd" not in text and all(c in text for c in "çğıöşü")
                    for link in re.findall(r"\]\(([^)]+)\)",text):
                        assert posixpath.normpath(posixpath.join(posixpath.dirname(name),link)) in names
                elif name.endswith(".png"):
                    with Image.open(BytesIO(data)) as image:
                        image.verify()
        pending.rename(output)
    print(f"{output} · {len(expected)} dosya · {output.stat().st_size} bayt · {sha256(output)}")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",action="store_true")
    if parser.parse_args().archive:
        archive()
    else:
        result = load_json(ROOT/"sonuclar.json")
        plots(result)
        report(result)
