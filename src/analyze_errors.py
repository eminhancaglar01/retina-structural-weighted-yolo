"""Mevcut doğrulama parçaları için kutu ve kaçırılan nesne hata denetimi."""

from collections import Counter
import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT/"runs/final_improvement/error_analysis"

from capture_confidence_validation import DATA, FIXED_CONF, IOU, MODELS, ROOT, SEEDS
from generate_gaps import write_csv, write_json
from train_baseline_yolo26 import load_json


FP_NEG, FP_DUP, FP_IOU = "fp_negatif", "fp_fazladan_eslesen", "fp_dusuk_iou"
FN_IOU, FN_EMPTY = "fn_dusuk_iou", "fn_kutu_yok"
EVENTS = (FP_NEG,FP_DUP,FP_IOU,FN_IOU,FN_EMPTY)
NAMES = dict(zip(EVENTS,("Negatif parçada FP","Fazladan eşleşebilir kutu","Pozitifte düşük IoU FP",
                         "Düşük IoU ile FN","Eşik üstü kutu yok"),strict=True))


def save(name,records):
    write_csv(OUT/name,records,list(dict.fromkeys(key for r in records for key in r)))


def summarize(rows, errors):
    indexed = {(r["model"],r["seed"]):r for r in load_json(ROOT/"capture_checks.json")}
    runs, groups, recurrences, reasons = [],[],[],[]
    for model in MODELS:
        for seed in SEEDS:
            own = [r for r in rows if r["model"]==model and r["seed"]==seed]
            c = Counter({kind:sum(r[kind] for r in own) for kind in EVENTS})
            n = {"tp":sum(r["tp"] for r in own),"fp":sum(c[k] for k in EVENTS[:3]),"fn":sum(c[k] for k in EVENTS[3:])}
            assert all(v==indexed[model,seed][k] for k,v in n.items())
            assert len(own)==826 and n["tp"]+n["fn"]==708
            runs.append({"model":model,"seed":seed,**n,**c,
                         "fn_altta_eslesebilir":sum(r["fn_altta_eslesebilir"] for r in own),
                         "negatif_etkilenen_parca":sum(r[FP_NEG]>0 for r in own),
                         "pozitif_fp_parca":sum(r[FP_IOU]+r[FP_DUP]>0 for r in own)})
    for scope in (*MODELS,"tum"):
        own = [r for r in rows if scope=="tum" or scope==r["model"]]
        buckets = {}
        for r in own:
            if not r["gt"]:
                continue
            c,s,k = (r[key] for key in ("cap_px","S","kontrast_yesil"))
            bands = (("tur",r["tur"]),("boyut",r["boyut"]),
                     ("cap_px","7–<12" if c<12 else "12–<19" if c<19 else "19–28"),
                     ("S","≥0,32336" if s>=.32336 else "<0,32336"),
                     ("kontrast_yesil","≤4" if k<=4 else ">4–10" if k<=10 else ">10"))
            for key in bands:
                buckets.setdefault(key,[]).append(r)
        for (feature,band),subset in sorted(buckets.items()):
            fn = sum(r["fn"] for r in subset)
            ep = sum(r[FP_DUP]+r[FP_IOU]>0 for r in subset)
            groups.append({"model":scope,"ozellik":feature,"grup":band,"pozitif_kosu_parca":len(subset),
                           "benzersiz_parca":len({r["goruntu"] for r in subset}),"fn":fn,"fn_orani":fn/len(subset),
                           "fp_iceren_parca":ep,"fp_parca_orani":ep/len(subset),
                           "dusuk_iou_fp":sum(r[FP_IOU] for r in subset),"fazladan_fp":sum(r[FP_DUP] for r in subset)})
        for phase,subset in (("bulundu",[r for r in own if r["tp"]]),
                             ("kacirildi",[r for r in own if r["fn"]]),
                             ("pozitif_fp",[r for r in own if r[FP_DUP]+r[FP_IOU]>0])):
            for feature in ("cap_px","silinen_px","S","kontrast_yesil"):
                values = [r[feature] for r in subset]
                stats = np.quantile(values,(.25,.5,.75)).tolist() if values else [None]*3
                reasons.append({"model":scope,"durum":phase,"olcut":feature,"n":len(values),"q1":stats[0],
                                "medyan":stats[1],"q3":stats[2]})
    for metric in (FP_NEG,"fn"):
        repeated = {}
        for r in rows:
            if r[metric]:
                repeated.setdefault(r["goruntu"],[]).append(r)
        for key,items in repeated.items():
            recurrences.append({"durum":metric,"goruntu":key,"kaynak":items[0]["kaynak"],"kosu_n":len(items),
                                "standart_n":sum(x["model"]=="standart" for x in items),
                                "lambda_8_n":sum(x["model"]=="lambda_8" for x in items),
                                "kosular":", ".join(f"{x['model']}/{x['seed']}" for x in items)})
    assert len(errors)==sum(r["fp"]+r["fn"] for r in runs)
    return runs,groups,reasons,sorted(recurrences,key=lambda r:(r["durum"],-r["kosu_n"],r["goruntu"]))


def measure():
    annotations = load_json(ROOT/"validation_rows.json")
    with (PROJECT/"runs/final_audit/parca_ozellikleri.csv").open(encoding="utf-8-sig",newline="") as stream:
        contrast = {r["goruntu"]:float(r["kontrast_yesil"]) for r in csv.DictReader(stream) if r["bolum"]=="val"}
    assert set(contrast)=={r["goruntu"] for r in annotations if r["kutu_xyxy"] is not None}
    outputs,errors = [],[]
    for model in MODELS:
        for seed in SEEDS:
            captured = load_json(OUT/f"kutular_{model}_{seed}.json")
            for a in annotations:
                key = a["goruntu"]
                d = captured[key]
                positive = a["kutu_xyxy"] is not None
                meta = {"model":model,"seed":seed,"goruntu":key,"kaynak":a["kaynak"],"gt":int(positive),
                        "tur":a.get("tur"),"boyut":a.get("boyut"),"cap_px":a.get("cap_piksel"),
                        "silinen_px":a.get("silinen_piksel"),"S":a.get("S"),"kontrast_yesil":contrast.get(key)}
                all_boxes = [{"kutu_xyxy":b[:4],"guven":b[4],"iou":d["iou"][i] if positive else None,"tp":d["tp"][i]}
                             for i,b in enumerate(d["kutular"])]
                retained = [b for b in all_boxes if b["guven"]>=FIXED_CONF]
                counts = dict.fromkeys(EVENTS,0)
                found = sum(b["tp"] for b in retained)
                assert found<=int(positive)
                low = [b for b in all_boxes if b["tp"] and b["guven"]<FIXED_CONF]
                for box in retained:
                    if box["tp"]:
                        continue
                    cause = FP_NEG if not positive else FP_DUP if box["iou"]>=IOU else FP_IOU
                    counts[cause] += 1
                    error = {**meta,"hata":cause,**box,"etiket_xyxy":a["kutu_xyxy"],"esik_ustu":True}
                    if positive:
                        p,t = np.asarray(box["kutu_xyxy"]),np.asarray(a["kutu_xyxy"])
                        error["merkez_sapmasi_px"] = float(np.linalg.norm((p[:2]+p[2:]-t[:2]-t[2:])/2))
                        error["kutu_alan_orani"] = float(np.prod(p[2:]-p[:2])/np.prod(t[2:]-t[:2]))
                    errors.append(error)
                missed = positive and not found
                if missed:
                    cause = FN_IOU if retained else FN_EMPTY
                    counts[cause] += 1
                    exemplar = max(retained,key=lambda b:b["iou"]) if retained else max(low,key=lambda b:b["guven"],default=None)
                    errors.append({**meta,"hata":cause,
                        **(exemplar or {"kutu_xyxy":None,"guven":None,"iou":None,"tp":False}),
                        "etiket_xyxy":a["kutu_xyxy"],"esik_alti_eslesebilir":bool(low),"esik_ustu":bool(retained)})
                outputs.append({**meta,"tp":found,"fp":len(retained)-found,"fn":int(missed),**counts,
                    "fn_altta_eslesebilir":int(missed and bool(low)),
                    "en_iyi_iou_esik_ustu":max((b["iou"] for b in retained),default=None) if positive else None,
                    "en_yuksek_guven":max((b["guven"] for b in all_boxes),default=None)})
    return annotations,outputs,errors


def examples(annotations, errors, recurrent):
    lookup = {r["goruntu"]:r for r in annotations}
    recurrence = {r["goruntu"]:r["kosu_n"] for r in recurrent if r["durum"]==FP_NEG}
    picks = []
    for kind in EVENTS:
        pool = [r for r in errors if r["hata"]==kind]
        used,used_sources = set(),set()
        for _ in range(min(2,len(pool))):
            case = max((r for r in pool if r["goruntu"] not in used),
                       key=lambda r:(r["kaynak"] not in used_sources,recurrence.get(r["goruntu"],0),r["guven"] or 0),default=None)
            if case is not None:
                used.add(case["goruntu"])
                used_sources.add(case["kaynak"])
                picks.append(case)
    if not picks:
        return []
    figures = []
    for index,case in enumerate(picks,1):
        a = lookup[case["goruntu"]]
        x,y = a["parca_sol_ust_xy"]
        with Image.open(PROJECT/"data/raw/fives/train/Original"/a["kaynak"]) as photo:
            rgb = np.asarray(photo.convert("RGB").crop((x,y,x+512,y+512)))
        with Image.open(DATA/case["goruntu"]) as part:
            mask = np.asarray(part)[...,2]
        capture = load_json(OUT/f"kutular_{case['model']}_{case['seed']}.json")[case["goruntu"]]
        boxes = [(b[:4],f"{b[4]:.3f}","#ee6e5a","-") for b in capture["kutular"] if b[4]>=FIXED_CONF]
        if case["etiket_xyxy"] is not None:
            boxes.insert(0,(case["etiket_xyxy"],"Etiket","#43d48c","--"))
        if case["kutu_xyxy"] and case["guven"]<FIXED_CONF:
            boxes.append((case["kutu_xyxy"],f"Eşik altı {case['guven']:.3f}","#8bc8ff",":"))
        focus = [a[0] for a in boxes]
        x0 = max(0,int(min(b[0] for b in focus))-38)
        y0 = max(0,int(min(b[1] for b in focus))-38)
        x1 = min(512,int(max(b[2] for b in focus))+39)
        y1 = min(512,int(max(b[3] for b in focus))+39)
        fig,axes = plt.subplots(1,2,figsize=(9,4.6),layout="constrained")
        for ax,img,title in zip(axes,(rgb,mask),("Özgün retina parçası","Girdi damar maskesi"),strict=True):
            ax.imshow(img[y0:y1,x0:x1],cmap="gray",vmin=0,vmax=255)
            for (a,b,c,d),label,color,style in boxes:
                ax.add_patch(Rectangle((a-x0,b-y0),c-a,d-b,fill=False,color=color,linestyle=style,linewidth=1.5))
                ax.text(a-x0,b-y0-2,label,color=color,fontsize=7,backgroundcolor="#202020")
            ax.set(xlim=(-.5,x1-x0-.5),ylim=(y1-y0-.5,-.5),title=title)
            ax.axis("off")
        fig.suptitle(f"{NAMES[case['hata']]} · {MODELS[case['model']]} seed {case['seed']} · {case['kaynak']}")
        name = f"ornek_{index:02}_{case['hata']}.png"
        fig.savefig(OUT/name,dpi=235,facecolor="white")
        plt.close(fig)
        figures.append({**case,"png":name})
    return figures


def charts(runs,groups):
    fig,axes = plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
    labels = [f"{MODELS[r['model']]}\n{r['seed']}" for r in runs]
    for ax,keys,title in zip(axes,(EVENTS[:3],EVENTS[3:]),("Yanlış pozitif kutular","Kaçırılan kopukluklar"),strict=True):
        bottom = np.zeros(len(runs))
        for key,color in zip(keys,("#357891","#c67b32","#843b57")):
            amount = [r[key] for r in runs]
            ax.bar(labels,amount,bottom=bottom,label=NAMES[key],color=color)
            bottom += amount
        ax.set(title=title,ylabel="Sayı")
        ax.legend(fontsize=8)
    fig.savefig(OUT/"hata_dagilimi.png",dpi=260)
    plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(12,4),layout="constrained")
    for feature,ax in zip(("cap_px","kontrast_yesil","boyut"),axes,strict=True):
        model_rows = [[r for r in groups if r["model"]==model and r["ozellik"]==feature] for model in MODELS]
        x = np.arange(len(model_rows[0]))
        for i,(model,rs) in enumerate(zip(MODELS,model_rows,strict=True)):
            ax.bar(x+(i-.5)*.36,[100*r["fn_orani"] for r in rs],.36,label=MODELS[model])
        ax.set(xticks=x,xticklabels=[r["grup"] for r in model_rows[0]],
               title={"cap_px":"Damar çapı (px)","kontrast_yesil":"Yerel kontrast","boyut":"Kopukluk boyutu"}[feature],
               ylabel="Kaçırma (%)")
    axes[0].legend()
    fig.suptitle("Pozitif doğrulama parçalarında betimsel kaçırma oranları · üç seed")
    fig.savefig(OUT/"ozelliklere_gore_kacirma.png",dpi=260)
    plt.close(fig)


def report(runs,groups,measures,recurrent,figures,check,errors):
    fp = sum(r["fp"] for r in runs)
    fn = sum(r["fn"] for r in runs)
    totals = {k:sum(r[k] for r in runs) for k in EVENTS}
    shared = [r for r in recurrent if r["durum"]==FP_NEG]
    both = sum(r["standart_n"]>0 and r["lambda_8_n"]>0 for r in shared)
    recovered = sum(r["fn_altta_eslesebilir"] for r in runs)
    local = [r for r in errors if r["hata"]==FP_IOU]
    negative = [r for r in errors if r["hata"]==FP_NEG]
    geometry = {"dusuk_iou_fp":len(local),"ortusmesiz_n":sum(r["iou"]==0 for r in local),
                "medyan_merkez_sapmasi_px":median(r["merkez_sapmasi_px"] for r in local),
                "medyan_alan_orani":median(r["kutu_alan_orani"] for r in local),
                "benzersiz_parca":len({r["goruntu"] for r in local}),
                "benzersiz_kaynak":len({r["kaynak"] for r in local})}
    fn_recurrent = [r for r in recurrent if r["durum"]=="fn"]
    lines = ["# Retina damar kopukluğu · doğrulama hata analizi","",
             "Altı koşuda mevcut 826 doğrulama parçası değerlendirildi. Parçaların 708’i bir kopukluk içeriyordu, "
             "118’i negatifti. Güven ≥0,25, IoU ≥0,50 ve güven sırasına göre bire bir eşleştirme kullanıldı. "
             "Güven ve eşleşme arşivi kullanıldı. Arşivde kutu koordinatları bulunmadığından aynı doğrulama çıkarımı "
             "yeniden çalıştırıldı ve her tahmin önceki güven ve eşleşme kaydıyla doğrulandı. Gerçek ölçek ve dolgu "
             "bilgisiyle alınan kutular Ultralytics dönüşümüyle ve hedef parça koordinatlarıyla denetlendi.","",
             f"Toplam **{fp} yanlış pozitif kutu** ve **{fn} kaçırılan kopukluk** kaydedildi. "
             "Bu toplamlar altı koşunun olay sayılarıdır. Aynı parça birden çok koşuda yer alabilir. "
             "Pozitif bir parçadaki düşük IoU kutusu bir FP’dir ve hiçbir kutu eşleşmezse aynı parça bir FN de üretir.","",
             "| Model | Seed | TP | FP | FN | Negatifte FP | Pozitifte fazladan eşleşebilir kutu | Pozitifte düşük IoU FP | FN düşük IoU | FN kutu yok |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in runs:
        numbers = " | ".join(str(r[k]) for k in ("tp","fp","fn",*EVENTS))
        lines.append(f"| {MODELS[r['model']]} | {r['seed']} | {numbers} |")
    lines += ["",f"Negatif parça FP’leri {len(shared)} benzersiz parçaya yayıldı. Bunların {both} tanesinde iki model "
              f"ailesi de en az bir seed’de hata yaptı. Toplam {recovered}/{fn} FN için 0,25’in altında IoU ≥0,50’ye "
              "ulaşan bir aday vardı. Aynı adayların kabul edilmesi FP sayısını da etkileyebileceğinden bu sayı yeni bir "
              "eşik önerisi olarak kullanılmadı.","",
              f"FN olayları {len(fn_recurrent)} benzersiz parça ve {len({r['kaynak'] for r in fn_recurrent})} "
              f"kaynakta toplandı. Pozitifte düşük IoU kutularının {geometry['ortusmesiz_n']}/{len(local)} tanesi "
              f"referans kutuyla hiç örtüşmedi. Medyan merkez sapması {geometry['medyan_merkez_sapmasi_px']:.1f} px, "
              f"medyan tahmin/etiket kutu alanı oranı {geometry['medyan_alan_orani']:.2f}. "
              "Bu olayların çoğu küçük bir hizalama sapmasından ziyade parça içinde başka bir bölgeye tespit konmasıyla "
              "uyumlu. Ek kutunun gerçek anatomik hata olup olmadığı bu kontrollü etiketlerden çıkarılamaz.","",
              "## Pozitif parça özellikleri","",
              "Oranların paydası ilgili gruptaki koşu-parça sayısıdır. Altı koşu aynı parçaları kullandığı için oranlar "
              "betimseldir. Yerel kontrast, gerçek kesi alanındaki yeşil kanal medyanı ile yakın referans dışı arka plan "
              "medyanı arasındaki farktan oluşan önceki denetim ölçümüdür. Pozitif parçada birden fazla FP olsa da "
              "özellik tablosunda parça bir kez sayılır. Negatifte kopukluk tipi, boyutu, çapı, önem puanı ve kesi "
              "kontrastı tanımsız bırakıldı.","",
              "| Özellik | Grup | Pozitif koşu-parça | FN | Kaçırma % | FP içeren pozitif koşu-parça |",
              "|---|---|---:|---:|---:|---:|"]
    labels = {"tur":"Kopukluk tipi","boyut":"Boyut","cap_px":"Çap (px)","S":"Önem puanı","kontrast_yesil":"Yerel kontrast"}
    for r in groups:
        if r["model"]=="tum":
            lines.append(f"| {labels[r['ozellik']]} | {r['grup']} | {r['pozitif_kosu_parca']} | {r['fn']} | "
                         f"{100*r['fn_orani']:.2f} | {r['fp_iceren_parca']} |")
    lines += ["","| Durum | Medyan çap (px) | Medyan silinen piksel | Medyan S | Medyan kontrast |",
              "|---|---:|---:|---:|---:|"]
    for phase in ("bulundu","kacirildi","pozitif_fp"):
        m = [r for r in measures if r["model"]=="tum" and r["durum"]==phase]
        vals = " | ".join(f"{x['medyan']:.3f}" if x["medyan"] is not None else "—" for x in m)
        lines.append(f"| {phase} | {vals} |")
    lines += ["","Kaçırmaların tamamı 12 px altındaki damar grubunda ve düşük önem grubunda görüldü. Yerel kontrast "
              "boyunca kaçırma oranı tek yönlü değişmedi. Düşük ve yüksek uçlarda orta gruptan daha fazla kaçırma "
              "görüldü. Çap, önem ve kontrastın bağımsız etkileri bu veriden ayrıştırılamaz.","",
              "## Sonraki geliştirme için teknik değerlendirme","",
              f"- Gerçek negatifteki {totals[FP_NEG]} kutunun tamamı {negative[0]['goruntu']} parçasında "
              f"aynı bölgede ve {min(r['guven'] for r in negative):.3f}–{max(r['guven'] for r in negative):.3f} "
              "güven aralığındaydı. Görselde kutu birbirine yakın damar uçları arasındaki boşluğa oturuyor. "
              "Benzer görünümlü zor negatifler, yalnız eğitim kaynaklarından seçilerek bir sonraki deneyde "
              "sınanabilir. Tek bir negatif vaka geniş çaplı zor negatif madenciliğini gerekçelendirmek için sınırlı kanıttır.",
              f"- Pozitiflerde {totals[FP_IOU]} düşük IoU kutusu ve {totals[FP_DUP]} fazladan eşleşebilir kutu bulundu. "
              "Düşük IoU hataları için merkez sapması ile kutu boyutu uyumunu ayrı incelemek, fazladan kutular için "
              "ise tek nesneli parçalardaki çoklu tahminleri ayrı izlemek gerekir.",
              "- Alt gruplardaki hata sayıları ve bazı hataların aynı kaynakta tekrarlanması kesin genellemeyi "
              "desteklemiyor. Negatif örnek seçiminin yararı bu çalışmada ölçülmedi. Karşılaştırma yapılırsa 0,25/0,50 "
              "protokolünde negatif FP, pozitif Recall ve yerelleştirme hatalarının birlikte izlenmesi gerekir.","",
              "## Görsel kanıt","",
              "Yeşil kesikli kutu etiket, kırmızı kutu 0,25 eşiğini geçen tahmin, mavi noktalı kutu gösterilen eşik altı "
              "adaydır. Mevcut olmayan hata kategorileri için örnek üretilmedi.",""]
    for f in figures:
        lines.append(f"- [{NAMES[f['hata']]} · {MODELS[f['model']]} seed {f['seed']} · {f['kaynak']}]({f['png']})")
    lines += ["","[Koşu tablosu](kosu_ozeti.csv) · [Hata kayıtları](hatalar.csv) · [Özellik tabloları](ozellik_gruplari.csv) · "
              "[Tekrarlanan vakalar](tekrarlanan_hatalar.csv) · [Hata grafiği](hata_dagilimi.png) · "
              "[Özellik grafiği](ozelliklere_gore_kacirma.png) · [JSON özet](ozet.json)",""]
    (OUT/"rapor.md").write_text("\n".join(lines),encoding="utf-8")
    write_json(OUT/"ozet.json",{"guven":FIXED_CONF,"iou":IOU,"split":"val","parca":826,"pozitif":708,"negatif":118,
               "toplamlar":{"fp":fp,"fn":fn,**totals},"benzersiz_fp_negatif":len(shared),"iki_ailede_fp_negatif":both,
               "esik_alti_eslesebilir_fn":recovered,"pozitif_fp_geometri":geometry,
               "kosular":runs,"ozellik_gruplari":groups,"nicel_ozet":measures,
               "ornekler":figures,"girdi_denetimi":check})


def main():
    check = load_json(OUT/"girdi_denetimi.json")
    annotations,rows,errors = measure()
    runs,groups,measures,recurrent = summarize(rows,errors)
    for name,records in (("kosu_ozeti.csv",runs),("parca_tahmin_ozeti.csv",rows),("hatalar.csv",errors),
                         ("ozellik_gruplari.csv",groups),("nicel_ozellikler.csv",measures),("tekrarlanan_hatalar.csv",recurrent)):
        save(name,records)
    figures = examples(annotations,errors,recurrent)
    charts(runs,groups)
    report(runs,groups,measures,recurrent,figures,check,errors)
    print(f"Hata analizi tamamlandı · {len(rows)} koşu-parça · {len(errors)} olay · {len(figures)} örnek")


if __name__=="__main__":
    main()
