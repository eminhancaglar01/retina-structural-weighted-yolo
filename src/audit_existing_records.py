"""Kayıtları ve yerel girdi dönüşümlerini denetler. Model veya onarım çalıştırmaz."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import ks_2samp
from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_yolo_dataset
from ultralytics.utils.metrics import compute_ap

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT/"runs/final_audit"
VAL = PROJECT/"runs/repair_optimization"
TEST = PROJECT/"runs/final_test"
DATA = PROJECT/"data/processed"
RAW = PROJECT/"data/raw/fives"
MODELS = ("standart","lambda_8")
METRICS = ("map50","map50_95","precision","recall","f1","weighted_recall","high_recall")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def save_csv(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def numbers(value):
    if not isinstance(value,str):
        return value
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return value


def equal(a,b):
    a,b = numbers(a),numbers(b)
    return np.isclose(a,b,atol=1e-12,rtol=0) if isinstance(a,(int,float)) and isinstance(b,(int,float)) else a==b


def box_iou(a,b):
    a,b = np.asarray(a),np.asarray(b)
    inter = np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
    union = np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter
    return float(inter/union) if union else 0.


def loader_probe(directory,split,rect):
    # Önbelleğin varlığını zorunlu tutup yazma girişimini engeller.
    from unittest.mock import patch
    cache = directory/f"labels/{split}.cache"
    before = sha(cache)
    cfg = get_cfg(overrides={"imgsz":512,"rect":rect,"task":"detect","cache":False,"mode":"val"})
    with patch("ultralytics.data.dataset.save_dataset_cache_file",side_effect=RuntimeError("Salt okunur denetim")):
        ds = build_yolo_dataset(cfg,str(directory/f"images/{split}"),8,{"names":{0:"gap"},"channels":3},
                                mode="val",stride=32)
        image = ds[0]
    assert sha(cache)==before
    path = Path(image["im_file"])
    with Image.open(path) as png:
        rgb = np.asarray(png)
    ratio,(pad_x,pad_y) = image["ratio_pad"] if rect else (image["ratio_pad"],(0,0))
    pad_x,pad_y = int(pad_x),int(pad_y)
    tensor = image["img"].numpy()
    assert np.array_equal(tensor[:,pad_y:pad_y+512,pad_x:pad_x+512],rgb.transpose(2,0,1))
    return {"parca_hw":list(rgb.shape[:2]),"tensor_hw":list(tensor.shape[1:]),"dolgu_xy":[pad_x,pad_y],
            "oran":list(ratio),"ornek":path.name,"parca_sayisi":len(ds),
            "tum_grup_boyutlari":np.unique(ds.batch_shapes,axis=0).tolist() if rect else [[512,512]]}


def inspect_tiles(annotations,folder,split):
    photo,reference,last = None,None,None
    samples = []
    training = "train" if split=="val" else "test"
    for r in annotations.values():
        key = r["goruntu"]
        if r["kaynak"]!=last:
            last = r["kaynak"]
            with Image.open(RAW/training/"Original"/last) as image:
                photo = np.asarray(image.convert("RGB"))
            with Image.open(RAW/training/"Ground truth"/last) as image:
                reference = np.asarray(image.convert("L"))>0
            assert reference.shape==photo.shape[:2]
        x,y = r["parca_sol_ust_xy"]
        tile = photo[y:y+512,x:x+512]
        ref = reference[y:y+512,x:x+512]
        with Image.open(folder/key) as image:
            encoded = np.asarray(image)
        assert encoded.shape==(512,512,3)
        assert np.array_equal(encoded[...,0],tile[...,1])
        assert np.array_equal(encoded[...,1],cv2.cvtColor(tile,cv2.COLOR_RGB2GRAY))
        assert np.isin(encoded[...,2],(0,255)).all()
        damaged = encoded[...,2]>0
        assert not np.any(damaged & ~ref)
        if r["kutu_xyxy"] is None:
            assert np.array_equal(ref,damaged)
            continue
        erased = ref & ~damaged
        assert erased.sum()==r["silinen_piksel"]
        l,t,b,c = r["kutu_xyxy"]
        ry,rx = np.nonzero(erased)
        assert (rx.min(),ry.min(),rx.max()+1,ry.max()+1)==(l,t,b,c)
        yy = slice(max(0,t-40),min(512,c+40))
        xx = slice(max(0,l-40),min(512,b+40))
        green = encoded[yy,xx,0]
        mask = ref[yy,xx]
        cut = erased[yy,xx]
        radius = min(28,max(5,round(r["cap_piksel"])))
        ring = cv2.dilate(cut.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1)))>0
        background = green[ring & ~mask & (green>=12)]
        vessel = green[cut & (green>=5)]
        contrast = float(np.median(background)-np.median(vessel)) if len(vessel)>=4 and len(background)>=8 else None
        samples.append({"bolum":split,"goruntu":key,"kaynak":last,"tur":r["tur"],"boyut":r["boyut"],
                        "cap_px":r["cap_piksel"],"silinen_px":r["silinen_piksel"],"S":r["S"],
                        "kontrast_yesil":contrast,"kontrast_damar_n":len(vessel),"kontrast_arka_plan_n":len(background),
                        "tam_yukseklik":photo.shape[0],"tam_genislik":photo.shape[1]})
    return samples


def examine_boxes(split,annotations,boxes,decisions,offset):
    samples = []
    for model in MODELS:
        for key,row in annotations.items():
            saved = boxes[model][key]
            case = decisions[model,"v2",key]
            ordered = sorted(saved,key=lambda r:-r[4])
            assert [[*d["kutu_xyxy"],d["yolo_guven"]] for d in case["kararlar"]]==ordered
            if row["kutu_xyxy"] is None or not ordered:
                continue
            x,y = row["parca_sol_ust_xy"]
            tile = np.asarray(ordered[0][:4])-[x,y,x,y]
            gt = np.asarray(row["kutu_xyxy"])
            dx,dy = ((tile-gt)[:2]+(tile-gt)[2:])/2
            shift = np.tile(offset,2)
            samples.append({"bolum":split,"model":model,"goruntu":key,"dx":float(dx),"dy":float(dy),
                            "iou_kayitli":box_iou(tile,gt),"iou_dolgu_cikarilinca":box_iou(np.clip(tile-shift,0,512),gt),
                            "guven":ordered[0][4]})
    return samples


def rejected_counts(split,records):
    result = []
    for model in MODELS:
        for version in ("v1","v2"):
            selected = [d for r in records if r["model"]==model and r["surum"]==version for d in r["kararlar"]]
            for scope,items in (("kutu",selected),("aday",[a for d in selected for a in d["adaylar"]])):
                key = "neden" if scope=="kutu" else "durum"
                counts = Counter(item[key] for item in items)
                result.extend({"bolum":split,"model":model,"surum":version,"duzey":scope,"neden":k,"n":v,
                               "payda":len(items),"oran":v/len(items)} for k,v in sorted(counts.items()))
    return result


def groups(samples,records,split):
    result = []
    positive = {r["goruntu"]:r for r in samples if r["bolum"]==split}
    attrs = {}
    for key,r in positive.items():
        diameter = r["cap_px"]
        attrs[key] = (("hepsi","pozitif"),("tur",r["tur"]),("boyut",r["boyut"]),
                      ("cap","7–<12" if diameter<12 else "12–<19" if diameter<19 else "19–28"),
                      ("onem","yuksek" if r["S"]>=.32336 else "diger"))
    for model in MODELS:
        for version in ("v1","v2"):
            counts = {}
            for r in records:
                if (r["model"],r["surum"])!=(model,version) or r["goruntu"] not in attrs:
                    continue
                for group in attrs[r["goruntu"]]:
                    counts.setdefault(group,Counter())[r["sonuc"]]+=1
            for (group,value),counter in counts.items():
                n = sum(counter.values())
                result.append({"bolum":split,"model":model,"surum":version,"grup":group,"deger":value,
                               "n":n,"basari":counter["basarili"],"ret":counter["reddedildi"],
                               "tespit_yok":counter["tespit_yok"],"basarisiz":counter["basarisiz"],"oran":counter["basarili"]/n})
    return result


def distribution(samples):
    rows = []
    for key in ("cap_px","silinen_px","S","kontrast_yesil"):
        values = [[r[key] for r in samples if r["bolum"]==split and r[key] is not None] for split in ("val","test")]
        ks = float(ks_2samp(*values).statistic)
        for split,x in zip(("val","test"),values,strict=True):
            q1,median,q3 = np.quantile(x,[.25,.5,.75])
            rows.append({"bolum":split,"olcut":key,"n":len(x),"eksik":sum(r["bolum"]==split for r in samples)-len(x),
                         "ortalama":float(np.mean(x)),"q1":float(q1),"medyan":float(median),"q3":float(q3),"KS_D":ks})
    return rows


def validate_final(final, val, repair, annotations, box_sets, pad):
    results = []

    def check(label,actual,expected):
        results.append({"denetim":label,"beklenen":expected,"hesaplanan":actual,"eslesti":bool(equal(actual,expected))})

    manifest = read_json(TEST/"final_manifest.json")
    for name,digest in manifest["ciktilar"].items():
        check(f"Manifest SHA256 {name}",sha(PROJECT/name),digest)
    for section, filename in (("tespit","detection_comparison.csv"),("tekrar","repeat_test_summary.csv"),
                               ("alt_grup","subgroup_results.csv"),("bootstrap","bootstrap_confidence_intervals.csv")):
        disk = read_csv(TEST/filename)
        check(f"{section} CSV/JSON satır",len(disk),len(final[section]))
        check(f"{section} CSV/JSON alan farkı",sum(not equal(v,a.get(k)) for a,b in zip(disk,final[section])
                                                 for k,v in b.items()),0)
    parts = [r for r in read_csv(TEST/"per_image_results.csv") if r["asama"]=="tespit"]
    summaries = {}
    for record in final["tespit"]:
        model,seed = record["model"],record["seed"]
        rows = [r for r in parts if r["model"]==model and int(r["seed"])==seed]
        name = f"{model}/{seed}"
        check(f"{name} tespit parça",len(rows),1400)
        tp,fp,gt = (sum(int(r[k]) for r in rows) for k in ("tp","fp","gt"))
        high = [r for r in rows if r["yuksek"]=="True"]
        weighted = sum(float(r["ortak_w"])*int(r["tp"]) for r in rows)/sum(float(r["ortak_w"]) for r in rows)
        high_recall = sum(int(r["tp"]) for r in high)/len(high)
        values = {"tp":tp,"fp":fp,"fn":gt-tp,"gt":gt,"precision":tp/(tp+fp),"recall":tp/gt,
                  "f1":2*tp/(tp+fp+gt),"weighted_recall":weighted,"high_recall":high_recall}
        with np.load(TEST/f"ap_{model}_{seed}.npz") as ap:
            matrix = ap["tp"]
            ranks = np.arange(1,len(matrix)+1)
            aps = [compute_ap(col.cumsum()/gt,col.cumsum()/ranks)[0] for col in matrix.T]
        values.update(map50=float(aps[0]),map50_95=float(np.mean(aps)))
        summaries[model,seed] = values
        for key,value in values.items():
            check(f"{name} {key}",value,record[key])
        if seed==42:
            matches = {}
            for r in rows:
                key = r["goruntu"]
                site = annotations["test"][key]
                x,y = site["parca_sol_ust_xy"]
                shift = np.array([x,y,x,y])+np.tile(pad,2)
                gt_box = site["kutu_xyxy"]
                boxes = box_sets["test"][model][key]
                match = int(gt_box is not None and any(box_iou(np.asarray(b[:4])-shift,gt_box)>=.5 for b in boxes))
                matches[key] = (match,len(boxes)-match)
            check(f"{name} tespit TP/FP, kutu dolgusunu çıkarınca parça farkı",
                  sum(matches[r["goruntu"]]!=(int(r["tp"]),int(r["fp"])) for r in rows),0)
    for r in final["tekrar"]:
        k,g = r["metrik"],r["grup"]
        values = [summaries[g,s][k] if g in MODELS else summaries["lambda_8",s][k]-summaries["standart",s][k]
                  for s in (42,43,44)]
        for m,v in zip(("seed_42","seed_43","seed_44","ortalama","ornek_ss"),(*values,mean(values),stdev(values)),strict=True):
            check(f"{g} {k} {m}",v,r[m])
    csv_repairs = {(r["model"],r["surum"]):r for r in read_csv(TEST/"repair_comparison.csv")}
    for split in ("val","test"):
        for model in MODELS:
            for version in ("v1","v2"):
                owned = [r for r in repair[split] if (r["model"],r["surum"])==(model,version)]
                prefix = f"{split}/{model}/{version}"
                old = val["models"][model][version] if split=="val" else next(
                    r for r in final["onarim"] if (r["model"],r["surum"])==(model,version))
                positive = [r for r in owned if r["tur"]!="negatif"]
                check(f"{prefix} n",len(owned),old["goruntu"])
                check(f"{prefix} pozitif",len(positive),old["pozitif"])
                status = Counter(r["sonuc"] for r in owned)
                for k,v in old["sonuclar"].items():
                    check(f"{prefix} {k}",status[k],v)
                for k,v in old["toplamlar"].items():
                    check(f"{prefix} {k}",sum(numbers(r[k]) for r in owned),v)
                for scope,rows in (("tum",owned),("pozitif",positive)):
                    for k,v in old["ortalamalar"][scope].items():
                        values = [numbers(r[k]) for r in rows if numbers(r[k]) is not None]
                        check(f"{prefix} {scope} {k}",mean(values) if values else None,v)
                if split=="test":
                    disk = csv_repairs[model,version]
                    check(f"{prefix} CSV başarı",numbers(disk["basari_orani"]),status["basarili"]/len(positive))
                    totals = old["toplamlar"]
                    false = totals["yanlis_piksel"]
                    check(f"{prefix} CSV yanlış ekleme",numbers(disk["yanlis_ekleme_orani"]),false/(false+totals["geri_kazanilan"]))
    boot = final["bootstrap"]
    check("68 bootstrap karşılaştırması",len(boot),68)
    check("Bootstrap kayıt yapısı ve [−1,1] güven aralığı",
          sum(r["tekrar"]==r["tanimli_tekrar"]==10000 and r["kume"]==199 and -1<=r["ga95_alt"]<=r["ga95_ust"]<=1 for r in boot),68)
    for r in boot:
        if r["asama"]!="tespit":
            continue
        seeds = [int(r["karsilastirma"][-2:])] if r["karsilastirma"][-2:].isdigit() else [42,43,44]
        k = r["metrik"]
        check(f"Bootstrap nokta {r['karsilastirma']} {k}",
              mean(summaries["lambda_8",s][k]-summaries["standart",s][k] for s in seeds),r["fark"])
    return results


def plots(samples, geometry, causes):
    names = {"cap_px":"Damar çapı (piksel)","silinen_px":"Silinen damar pikseli",
             "S":"Yapısal önem puanı","kontrast_yesil":"Yeşil kanal kontrastı"}
    colors = {"val":"#24708A","test":"#C45D34"}
    labels = {"val":"Doğrulama","test":"Bağımsız test"}
    fig,axes = plt.subplots(2,2,figsize=(10,6),layout="constrained")
    for (key,title),ax in zip(names.items(),axes.flat,strict=True):
        for split in labels:
            x = np.sort([r[key] for r in samples if r["bolum"]==split and r[key] is not None])
            ax.step(x,np.arange(1,len(x)+1)/len(x),color=colors[split],label=labels[split])
        ax.set(xlabel=title,ylabel="Birikimli oran")
    axes.flat[0].legend()
    fig.suptitle("Doğrulama ve bağımsız test veri dağılımları")
    fig.savefig(OUT/"veri_dagilimlari.png",dpi=300)
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    for split in labels:
        selected = [r for r in geometry if r["bolum"]==split and r["model"]=="lambda_8"]
        axes[0].scatter([r["dx"] for r in selected],[r["dy"] for r in selected],s=9,alpha=.35,color=colors[split],label=labels[split])
    axes[0].set(xlabel="Yatay merkez hatası (px)",ylabel="Dikey merkez hatası (px)",title="Kayıtlı kutu merkezi sapması")
    axes[0].set_aspect("equal")
    axes[0].legend()
    test = [r for r in geometry if r["bolum"]=="test" and r["model"]=="lambda_8"]
    axes[1].hist([[r["iou_kayitli"] for r in test],[r["iou_dolgu_cikarilinca"] for r in test]],
                 bins=np.linspace(0,1,21),label=["Kaydedilen koordinat","Dolgu çıkarılmış geometri"],color=["#C45D34","#24708A"])
    axes[1].set(xlabel="Kayıtlı etiketle IoU",ylabel="Parça sayısı",title="Kutu geometrisi karşılaştırması")
    axes[1].legend()
    fig.savefig(OUT/"kutu_koordinat_denetimi.png",dpi=300)
    plt.close(fig)
    fig,ax = plt.subplots(figsize=(10,4.7),layout="constrained")
    ordered = {"yeterli_uc_yok":"Yeterli uç yok","guvenli_aday_yok":"Güvenli aday yok",
               "aday_puani_yetersiz":"Aday puanı yetersiz","benzer_guvenli_adaylar":"Benzer adaylar",
               "guvenli_kopru":"Kabul edilen köprü"}
    relevant = {(r["bolum"],r["neden"]):r["oran"] for r in causes
                if (r["model"],r["surum"],r["duzey"])==("lambda_8","v2","kutu")}
    x = np.arange(len(ordered))
    for i,split in enumerate(labels):
        ax.bar(x+(i-.5)*.37,[100*relevant.get((split,k),0.) for k in ordered],.37,color=colors[split],label=labels[split])
    ax.set(xticks=x,xticklabels=ordered.values(),ylabel="Kutu kararlarının yüzdesi",title="λ=8 V2 kutu kararları ve ret nedenleri")
    ax.tick_params(axis="x",rotation=15)
    ax.legend()
    fig.savefig(OUT/"ret_nedenleri.png",dpi=300)
    plt.close(fig)


def main():
    test = read_json(TEST/"final_test_report.json")
    val = read_json(VAL/"summary.json")
    protocol = read_json(TEST/"frozen_protocol.json")
    frozen_file = VAL/"frozen.json"
    assert sha(frozen_file)==val["frozen_sha256"]==protocol["v2_json_sha256"]
    assert read_json(frozen_file)["parametreler"]==val["v2"]==protocol["v2"]
    assert protocol["confidence"]==val["yolo_conf"]==.25 and protocol["high_cutoff"]==val["cutoff"]
    for model in MODELS:
        asset = protocol["models"][f"{model}/42"]
        assert sha(PROJECT/asset["path"])==asset["sha256"]==val["model_sha256"][model]
    dirs = {"val":DATA/"yolo_gap_full","test":DATA/"yolo_gap_test"}
    # YOLO.val() rect=True varsayar. Aynı kare dosyalarda predict'in LetterBox girdisi 512'dir.
    probes = {split:loader_probe(folder,split,rect=split=="test") for split,folder in dirs.items()}
    assert probes["test"]["tensor_hw"]==[544,544] and probes["test"]["dolgu_xy"]==[16,16]
    annotations = {split:{r["goruntu"]:r for r in read_json(folder/"annotations.json") if r["bolum"]==split}
                   for split,folder in dirs.items()}
    box_sets = {"val":read_json(VAL/"validation_boxes.json"),"test":read_json(TEST/"seed42_boxes.json")}
    repair = {"val":read_csv(VAL/"metrics.csv"),"test":read_json(TEST/"repair_cases.json")}
    audits = {"val":read_json(VAL/"decisions.json"),"test":read_json(TEST/"repair_decisions.json")}
    samples,geometry,causes,subgroups = [],[],[],[]
    for split in dirs:
        samples.extend(inspect_tiles(annotations[split],dirs[split],split))
        decisions = {(d["model"],d["surum"],d["goruntu"]):d for d in audits[split]}
        geometry.extend(examine_boxes(split,annotations[split],box_sets[split],decisions,probes[split]["dolgu_xy"]))
        causes.extend(rejected_counts(split,audits[split]))
        subgroups.extend(groups(samples,repair[split],split))
        print(f"{split} denetlendi · {len(annotations[split])} parça",flush=True)
    stats = distribution(samples)
    checks = validate_final(test,val,repair,annotations,box_sets,probes["test"]["dolgu_xy"])
    for filename,table in (("parca_ozellikleri.csv",samples),("veri_dagilimi.csv",stats),
                           ("kutu_koordinatlari.csv",geometry),("ret_nedenleri.csv",causes),
                           ("onarim_alt_gruplari.csv",subgroups),("sayisal_tutarlilik.csv",checks)):
        save_csv(filename,table)
    plots(samples,geometry,causes)
    geometry_summary = []
    for split in dirs:
        for model in MODELS:
            selected = [r for r in geometry if (r["bolum"],r["model"])==(split,model)]
            geometry_summary.append({"bolum":split,"model":model,"n":len(selected),
                                     **{f"{k}_medyan":float(np.median([r[k] for r in selected])) for k in
                                        ("dx","dy","iou_kayitli","iou_dolgu_cikarilinca")},
                                     **{f"{k}_ge_050":sum(r[k]>=.5 for r in selected) for k in
                                        ("iou_kayitli","iou_dolgu_cikarilinca")}})
    contrasts = []
    for split in dirs:
        items = [d for r in audits[split] if (r["model"],r["surum"])==("lambda_8","v2") for d in r["kararlar"]]
        for key in ("kontrast_mevcut","kontrast_yol","kontrast_orani","kanit_destegi"):
            medians = [float(np.median(v)) for d in items if (v:=[a[key] for a in d["adaylar"] if a.get(key) is not None])]
            contrasts.append({"bolum":split,"olcut":key,"n_kutu":len(medians),"tum_kutular":len(items),
                              "medyan":float(np.median(medians)) if medians else None})
    save_csv("aday_kontrasti.csv",contrasts)
    summary = {"parametreler":protocol["v2"],"frozen_sha256":sha(frozen_file),"problar":probes,"geometri":geometry_summary,
               "alt_gruplar":subgroups,"dagilim":stats,"aday_kontrasti":contrasts,"retler":causes,
               "sayisal_kontrol_n":len(checks),"uyusmayan_kontroller":[r for r in checks if not r["eslesti"]],
               "yeniden_model_calistirildi":False,"yeniden_onarim_calistirildi":False}
    (OUT/"audit_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"Tutarlılık denetimi · {len(checks)} ölçüt · {len(summary['uyusmayan_kontroller'])} fark",flush=True)


if __name__=="__main__":
    main()
