"""Yalnızca koordinat hatasından etkilenen onarım deneyini yeniden çalıştırır."""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

import final_test_report as publication
from final_repair import image_source, repair_source, repair_summary
from final_statistics import bootstrap, repeat_summary
from generate_gaps import write_csv, write_json
from prepare_corrected_boxes import OUTPUT, prepare
from prepare_final_test import DATA, MODELS, PROJECT_ROOT, ROOT, config
from prepare_yolo_gap_pilot import sha256
from run_final_test import rel, snapshot, verify
from train_baseline_yolo26 import load_json


def verify_original():
    before = load_json(ROOT/"input_sha256.json")
    execution = load_json(ROOT/"execution_sha256.json")["files"]
    old_outputs = load_json(ROOT/"final_manifest.json")["ciktilar"]
    archive = load_json(ROOT/"archive_integrity_final.json")["baslangic"]
    audit = snapshot(ROOT.with_name("final_audit").rglob("*"))
    prepared = snapshot(OUTPUT/name for name in ("seed42_boxes.json","seed42_boxes_network.json",
                                                "seed42_geometry.json","detection_integrity.json","box_alignment.csv"))
    protected = {**before,**execution,**old_outputs,**audit,**prepared,archive["path"]:archive["sha256"]}
    manifest = ROOT/"final_manifest.json"
    protected[rel(manifest)] = sha256(manifest)
    verify(protected)
    return protected


def rerun_repairs(rows, boxes, protocol):
    # Aynı işçi fonksiyonu referans ölçümlerini ve dondurulmuş algoritmaları uygular.
    groups = {}
    for r in rows:
        groups.setdefault(r["kaynak"],[]).append(r)
    jobs = [(group,{model:{r["goruntu"]:boxes[model][r["goruntu"]] for r in group} for model in MODELS},protocol)
            for group in groups.values()]
    records,audits = [],[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,(rs,ds) in enumerate(pool.map(repair_source,jobs),1):
            records.extend(rs)
            audits.extend(ds)
            if i%25==0:
                print(f"Düzeltilmiş onarım · {i}/{len(jobs)} test kaynağı",flush=True)
    assert len(records)==len(audits)==5600
    for audit in audits:
        sent = sorted(boxes[audit["model"]][audit["goruntu"]],key=lambda b:-b[4])
        assert [[*d["kutu_xyxy"],d["yolo_guven"]] for d in audit["kararlar"]]==sent
    write_json(OUTPUT/"repair_decisions.json",audits)
    write_json(OUTPUT/"repair_cases.json",records)
    return records,audits


def verify_repair_before(records):
    old = {(r["model"],r["surum"],r["goruntu"]):r for r in load_json(ROOT/"repair_cases.json")}
    for r in records:
        reference = old[r["model"],r["surum"],r["goruntu"]]
        assert all(v==reference[k] for k,v in r.items() if k.startswith("once_") or k in ("kutu","silinen_piksel"))


def alignment_figures(rows, boxes):
    with (OUTPUT/"box_alignment.csv").open(encoding="utf-8-sig",newline="") as f:
        points = list(csv.DictReader(f))
    lookup = {r["goruntu"]:r for r in rows}
    old = load_json(ROOT/"seed42_boxes.json")
    fig,axes = plt.subplots(2,2,figsize=(9,8),layout="constrained")
    results = []
    for i,model in enumerate(MODELS):
        selected = [r for r in points if r["model"]==model]
        iou = [[float(r[k]) for r in selected] for k in ("eski_iou","duzgun_iou")]
        results.append({"model":model,"n":len(selected),"iou_medyan_eski":median(iou[0]),
                        "iou_medyan_duzgun":median(iou[1]),"iou50_eski":sum(x>=.5 for x in iou[0]),
                        "iou50_duzgun":sum(x>=.5 for x in iou[1]),
                        **{f"medyan_{k}":median(float(r[k]) for r in selected)
                           for k in ("eski_dx","eski_dy","duzgun_dx","duzgun_dy")}})
        row = lookup[selected[0]["goruntu"]]
        ax = axes[i,0]
        photo,_ = image_source(row["kaynak"])
        x,y = row["parca_sol_ust_xy"]
        a,b,c,d = row["kutu_xyxy"]
        left,top = max(0,x+a-55),max(0,y+b-55)
        right,bottom = min(2048,x+c+55),min(2048,y+d+55)
        ax.imshow(photo[top:bottom,left:right])
        prior = max(old[model][row["goruntu"]],key=lambda k:k[4])[:4]
        current = max(boxes[model][row["goruntu"]],key=lambda k:k[4])[:4]
        for coords,color,style,label in (([a+x,b+y,c+x,d+y],"white","--","Referans etiket"),
                                         (prior,"#ff7062","-","Eski kutu"),
                                         (current,"#56e49b","-","Düzeltilmiş kutu")):
            x0,y0,x1,y1 = coords
            ax.add_patch(Rectangle((x0-left,y0-top),x1-x0,y1-y0,fill=False,edgecolor=color,
                                   linestyle=style,linewidth=1.5,label=label))
        ax.set(xlim=(-.5,right-left-.5),ylim=(bottom-top-.5,-.5),title=f"{publication.LABEL[model]} · {row['kaynak']}")
        ax.legend(fontsize=8,loc="lower right")
        ax.axis("off")
        ax = axes[i,1]
        ax.hist(iou,bins=np.linspace(0,1,21),label=("Eski kutu","Düzeltilmiş kutu"),color=("#d66753","#277b62"))
        ax.set(xlabel="Referans etiketle IoU",ylabel="Pozitif parça",title="En yüksek güvenli kutu")
        ax.legend(fontsize=8)
    fig.suptitle("Kutu düzeltmesinin tam maske üzerindeki geometrik etkisi")
    fig.savefig(OUTPUT/"kutu_hizalama.png",dpi=300)
    plt.close(fig)
    write_json(OUTPUT/"box_alignment_summary.json",results)
    return results


def correction_documents(report, old):
    path = OUTPUT/"final_results.md"
    text = path.read_text(encoding="utf-8")
    header = ("# Düzeltilmiş bağımsız FIVES test bulguları\n\n"
              "Bu klasördeki onarım metrikleri ve görselleri, ilk bağımsız testin koordinat hatasından "
              "etkilenen onarım sonuçlarının yerini alır. Tespit sonuçları önceki kayıtlarla doğrulandı. "
              "Neden ve regresyon kanıtı [düzeltme raporunda](correction_report.md) yer alır.")
    path.write_text(text.replace("# Bağımsız FIVES test bulguları",header,1),encoding="utf-8")
    path = OUTPUT/"final_experiment_summary.md"
    text = path.read_text(encoding="utf-8")
    correction = ("\n## Bağımsız testte uygulanan koordinat düzeltmesi\n\n"
                  "Model doğrulayıcısındaki kutular, her parça için kaydedilen ölçek ve dolgu ile özgün "
                  "512 × 512 koordinatlarına döndürüldü. Tam maske koordinatları parça başlangıcı eklenerek elde edildi. "
                  "Bu belgede kullanılan bağımsız onarım sonuçları düzeltilmiş dört koşuya aittir. "
                  "Tespit karşılaştırması ve model seçimi kayıtları aynıdır.\n")
    path.write_text(text+correction,encoding="utf-8")
    lines = ["# Bağımsız test koordinat düzeltmesi","",
             "İlk bağımsız testte Ultralytics doğrulayıcısı 512 × 512 kaynak parçaları 544 × 544 tensöre ortaladı. "
             "Onarım kutuları, tensör koordinatlarından özgün parçaya döndürülmeden tam maskeye aktarılmıştı. "
             "Teknik denetimde kutu merkezi artıkları her eksende yaklaşık 16 piksel olarak ölçüldü. "
             "Önceki dosyalar deney geçmişi olarak korundu. [Teknik denetim](../final_audit/teknik_denetim.md)","",
             "Düzeltme her parça için gerçek sol ve üst dolgu ile eksen ölçeklerini kullanır. Özgün parça koordinatlarına "
             "dönen kutular parça sınırında kırpılır, ardından tam maske başlangıcı eklenir. YOLO predict ile zaten özgün "
             "koordinatlarda elde edilen kutular doğrudan ortak ikinci adıma girer. Altı regresyon testi dolgu, dolgusuz "
             "girdi, eksenlere göre farklı ölçek, boş kutu listesi ve görüntü sınırını kapsadı.","",
             "Seed 42 iki checkpoint için aynı Ultralytics tespit çağrısı tekrarlandı. Ham kutular, güvenler, 10 IoU "
             "seviyesindeki TP dizileri, parça bazında TP/FP/FN ve mAP eski kayıtlarla eşleşti. Diğer dört checkpoint'in "
             "tespit metrikleri mevcut AP ve parça kayıtlarından doğrulandı. Doğrulama tarafında model başına 32 kayıtlı "
             "parça aynı predict koşullarıyla kontrol edildi. Referans etiketlerin kullanımı hizalama ölçümüyle sınırlıydı.","",
             "| Model | Medyan IoU önce → sonra | IoU ≥0,50 önce → sonra |",
             "|---|---:|---:|"]
    for r in report["kutu_hizalama"]:
        lines.append(f"| {publication.LABEL[r['model']]} | {r['iou_medyan_eski']:.4f} → {r['iou_medyan_duzgun']:.4f} | "
                     f"{r['iou50_eski']} → {r['iou50_duzgun']} / {r['n']} |")
    lines += ["","| Model / onarım | Başarılı önce → sonra | Düzeltilmiş başarı (%) | Ret | Tespit yok | Yanlış köprü |",
              "|---|---:|---:|---:|---:|---:|"]
    changes = []
    for r in report["onarim"]:
        prior = next(p for p in old["onarim"] if (p["model"],p["surum"])==(r["model"],r["surum"]))
        best = r["sonuclar"]
        before = prior["sonuclar"]["basarili"]
        lines.append(f"| {publication.LABEL[r['model']]} {r['surum'].upper()} | {before} → {best['basarili']} | "
                     f"{100*r['basari_orani']:.2f} | {best['reddedildi']} | {best['tespit_yok']} | "
                     f"{r['toplamlar']['yanlis_baglanti']} |")
        changes.append({"model":r["model"],"surum":r["surum"],"pozitif":r["pozitif"],"once_basarili":before,
                        "sonra_basarili":best["basarili"],"sonra_basarili_oran":r["basari_orani"],
                        "yuzde_puan_fark":100*(r["basari_orani"]-prior["basari_orani"])})
    lines += ["","Onarım algoritmaları, dondurulmuş parametreler ve başarı ölçütü aynen kullanıldı. Dört koşunun tüm "
              "onarım ölçütleri 1.400 parçadan yeniden üretildi. Eşleştirilmiş bootstrap, aynı 199 kaynak kümesiyle "
              "10.000 tekrar ve seed 42 üzerinden çalıştırıldı. Yanlış köprü ölçütü iki boyutlu referans bileşenlerine "
              "dayanır. Aynı bileşendeki yanlış kısa yolları ve anatomik doğruluğu kesin olarak belirleyemez.","",
              "[Düzeltilmiş bulgular](final_results.md) · [Hizalama görseli](kutu_hizalama.png) · "
              "[Bootstrap CSV](bootstrap_confidence_intervals.csv) · [Kayıt manifesti](final_manifest.json)",""]
    (OUTPUT/"correction_report.md").write_text("\n".join(lines),encoding="utf-8")
    write_csv(OUTPUT/"before_after_repair.csv",changes,list(changes[0]))


def main():
    start = perf_counter()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    assert not (OUTPUT/"final_manifest.json").exists(), "Düzeltilmiş tamamlanmış kayıt korunuyor."
    protected = verify_original()
    code = snapshot((Path(__file__).parent/name for name in (
        "repair_box_coordinates.py","test_repair_box_coordinates.py","prepare_corrected_boxes.py","run_final_test_corrected.py")))
    write_json(OUTPUT/"protected_inputs_sha256.json",protected)
    write_json(OUTPUT/"correction_code_sha256.json",code)
    old = load_json(ROOT/"final_test_report.json")
    protocol = old["protokol"]
    assert config()==protocol
    rows = load_json(DATA/"annotations.json")
    assert len(rows)==1400
    box_path = OUTPUT/"seed42_boxes.json"
    boxes = load_json(box_path) if box_path.exists() else prepare(rows)
    if (OUTPUT/"repair_cases.json").exists() and (OUTPUT/"repair_decisions.json").exists():
        cases,audits = (load_json(OUTPUT/name) for name in ("repair_cases.json","repair_decisions.json"))
    else:
        cases,audits = rerun_repairs(rows,boxes,protocol)
    verify_repair_before(cases)
    detection,detected,subgroups = load_json(ROOT/"detection_stage.json")
    repairs,repeats = repair_summary(cases,audits),repeat_summary(detection)
    intervals = bootstrap(detection,detected,cases)
    assert [r for r in intervals if r["asama"]=="tespit"]==[r for r in old["bootstrap"] if r["asama"]=="tespit"]
    alignment = alignment_figures(rows,boxes)
    verify(protected)
    verify(code)
    assert config()==protocol
    integrity = {"onceki_ve_dondurulmus_dosyalar":len(protected),"degisen_dosya":0,
                 "model_veri_ayari_dogrulandi":True,"onarim_oncesi_degerler_ayni":True}
    with patch.object(publication,"ROOT",OUTPUT):
        subgroups = publication.outputs(rows,detection,repeats,repairs,detected,cases,subgroups,intervals)
        publication.plots(repeats,repairs,rows,cases,boxes,protocol)
        report = {**old,"onarim":repairs,"alt_grup":subgroups,"bootstrap":intervals,"dosya_butunlugu":integrity,
                  "kutu_hizalama":alignment,"duzeltilmis":True,"yerine_gectigi":rel(ROOT),
                  "sure_s":perf_counter()-start}
        publication.documents(report)
    correction_documents(report,old)
    write_json(OUTPUT/"final_test_report.json",report)
    write_json(OUTPUT/"final_manifest.json",{"test_verisi":rel(DATA),"protokol":rel(ROOT/"frozen_protocol.json"),
               "dondurulmus_onarim":rel(ROOT.with_name("repair_optimization")/"frozen.json"),
               "onceki_rapor":rel(ROOT/"final_manifest.json"),"onceki_onarim_sonuclarinin_yerine_gecer":True,
               "aglar":protocol["models"],"butunluk":integrity,"girdi_sha256":rel(OUTPUT/"protected_inputs_sha256.json"),
               "kodlar":code,"ciktilar":snapshot(path for path in OUTPUT.rglob("*") if path.name!="final_manifest.json")})
    print("Düzeltilmiş sonuçlar yazıldı ve önceki dosyalar doğrulandı.",flush=True)


if __name__=="__main__":
    main()
