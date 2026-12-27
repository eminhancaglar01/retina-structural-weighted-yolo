"""Final ve önceki özetlerin kayıtlar arası aritmetik denetimi."""

import json
from collections import Counter

from audit_existing_records import DATA, OUT, PROJECT, TEST, VAL, equal, read_csv, read_json, save_csv, sha


def main():
    checks = []

    def check(label,actual,expected):
        checks.append({"denetim":label,"beklenen":expected,"hesaplanan":actual,"eslesti":bool(equal(actual,expected))})

    a = {r["goruntu"]:r for r in read_json(DATA/"yolo_gap_test/annotations.json")}
    detected = [r for r in read_csv(TEST/"per_image_results.csv") if r["asama"]=="tespit"]
    repair = read_json(TEST/"repair_cases.json")
    final = read_json(TEST/"final_test_report.json")
    for r in final["alt_grup"]:
        phase,model,seed = (r[k] for k in ("asama","model","seed"))
        candidates = [d for d in (detected if phase=="tespit" else repair) if d["model"]==model and int(d["seed"])==seed
                      and (phase=="tespit" or d["surum"]==r["surum"])]
        subset = []
        for d in candidates:
            m = a[d["goruntu"]]
            c = m.get("cap_piksel")
            if c is None:
                labels = {"tur":"negatif"}
            else:
                labels = {"tur":m["tur"],"boyut":m["boyut"],"onem":"yuksek" if m["S"]>=.32336 else "diger",
                          "cap_px":"7–<12" if c<12 else "12–<19" if c<19 else "19–28"}
            if labels.get(r["grup"])==r["deger"]:
                subset.append(d)
        prefix = f"{phase}/{model}/{seed}/{r['surum']}/{r['grup']}/{r['deger']}"
        check(f"{prefix} n",len(subset),r["n"])
        if phase=="tespit":
            tp = sum(int(d["tp"]) for d in subset)
            weights = [1+2*a[d["goruntu"]]["S"] for d in subset]
            check(f"{prefix} TP",tp,r["tp"])
            check(f"{prefix} Recall",tp/len(subset),r["recall"])
            check(f"{prefix} ağırlıklı Recall",sum(int(d["tp"])*w for d,w in zip(subset,weights))/sum(weights),r["weighted_recall"])
        else:
            success = sum(d["sonuc"]=="basarili" for d in subset)
            check(f"{prefix} başarı",success,r["basarili"])
            check(f"{prefix} başarı oranı",success/len(subset) if r["deger"]!="negatif" else None,r["basari_orani"])
            check(f"{prefix} gereksiz onarım",sum(d["sonuc"]=="gereksiz_onarim" for d in subset),r["gereksiz_onarim"])

    index = {(r["model"],r["surum"]):r for r in final["onarim"]}
    options = {"standart V2 − V1":(("standart","v2"),("standart","v1")),
               "λ=8 V2 − V1":(("lambda_8","v2"),("lambda_8","v1")),
               "λ=8 V2 − standart V1":(("lambda_8","v2"),("standart","v1")),
               "λ=8 V2 − standart V2":(("lambda_8","v2"),("standart","v2"))}

    def metric(row,k):
        total = row["toplamlar"]
        return {"basari_orani":row["basari_orani"],"dogru_ekleme_orani":1-row["yanlis_ekleme_orani"],
                "yanlis_baglanti_orani":total["yanlis_baglanti"]/total["kabul"],
                "negatif_onarim_orani":row["sonuclar"]["gereksiz_onarim"]/200,
                **row["ortalamalar"]["pozitif"]}[k]

    for r in final["bootstrap"]:
        if r["asama"]=="onarim":
            left,right = (index[i] for i in options[r["karsilastirma"]])
            check(f"Onarım bootstrap nokta {r['karsilastirma']} {r['metrik']}",
                  metric(left,r["metrik"])-metric(right,r["metrik"]),r["fark"])

    run = PROJECT/"runs/repeat_experiments/evaluation"
    repeat = read_json(run/"report.json")
    lambda_rows = {r["model"]:r for r in read_csv(PROJECT/"runs/lambda_optimization/performans.csv")}
    check("Doğrulama λ seçimi",max(lambda_rows,key=lambda k:float(lambda_rows[k]["map50_95"])),"λ=8")
    for row in repeat["by_seed"]:
        if row["seed"]!=42:
            continue
        source = lambda_rows["Standart" if row["model"]=="standart" else "λ=8"]
        for key in ("map50","map50_95","precision","recall","f1","weighted_recall"):
            check(f"Doğrulama ortak seed42 {row['model']} {key}",row[key],source[key])

    saved = read_csv(VAL/"groups.csv")
    by_group = {(r["model"],r["surum"],r["grup"]):r for r in saved}
    for r in read_csv(OUT/"onarim_alt_gruplari.csv"):
        if r["bolum"]!="val" or r["grup"] not in ("hepsi","tur","onem"):
            continue
        group = "tum_pozitif" if r["grup"]=="hepsi" else r["deger"]
        k = (r["model"],r["surum"],group)
        for old,new in (("n","n"),("basarili","basari"),("oran","oran")):
            check(f"Doğrulama alt grup {'/'.join(k)} {old}",r[new],by_group[k][old])

    locked = read_json(TEST/"execution_sha256.json")["files"]
    for name in ("src/final_detection.py","src/final_repair.py","src/repair_vessels.py","src/repair_vessels_v2.py",
                 "src/run_repair_optimization.py","src/run_vessel_repair.py"):
        check(f"Deney öncesi kod SHA256 {name}",sha(PROJECT/name),locked[name])

    for split, boxes_path, record_path in (("val",VAL/"validation_boxes.json",VAL/"decisions.json"),
                                          ("test",TEST/"seed42_boxes.json",TEST/"repair_decisions.json")):
        predictions = read_json(boxes_path)
        records = read_json(record_path)
        unequal = 0
        for r in records:
            ordered = sorted(predictions[r["model"]][r["goruntu"]],key=lambda k:-k[4])
            supplied = [[*d["kutu_xyxy"],d["yolo_guven"]] for d in r["kararlar"]]
            unequal += ordered!=supplied
        check(f"{split} iki sürümde kayıt ile onarım girdisi uyuşmazlığı",unequal,0)

    save_csv("ek_tutarlilik_kontrolleri.csv",checks)
    total = read_json(OUT/"audit_summary.json")
    total["ek_sayisal_kontrol_n"] = len(checks)
    total["ek_uyusmayan_kontroller"] = [r for r in checks if not r["eslesti"]]
    # Gözlenen veri bileşiminin etkisini, doğrulama içi başarı oranlarıyla betimler.
    def group(r):
        c = float(r["cap_px"])
        return (r["tur"],r["boyut"],"7–<12" if c<12 else "12–<19" if c<19 else "19–28",
                "yuksek" if float(r["S"])>=.32336 else "diger")

    features = read_csv(OUT/"parca_ozellikleri.csv")
    val_success = {r["goruntu"]:r["sonuc"]=="basarili" for r in read_csv(VAL/"metrics.csv")
                   if (r["model"],r["surum"])==("lambda_8","v2")}
    v = Counter(group(r) for r in features if r["bolum"]=="val")
    t = Counter(group(r) for r in features if r["bolum"]=="test")
    success = Counter(group(r) for r in features if r["bolum"]=="val" and val_success[r["goruntu"]])
    assert t.keys()<=v.keys()
    mix = [dict(zip(("tur","boyut","cap","onem"),key),val_n=v[key],val_basarili=success[key],
                test_n=t[key],val_orani=success[key]/v[key]) for key in sorted(t)]
    estimate = sum(r["test_n"]*r["val_orani"] for r in mix)/sum(t.values())
    save_csv("veri_bilesimi_standardizasyonu.csv",mix)
    total["veri_bilesimi_tanimlayici"] = {"val_gozlenen":sum(success.values())/sum(v.values()),
                                         "val_oranlari_test_bilesimiyle":estimate,"ortak_hucre":len(mix)}
    (OUT/"audit_summary.json").write_text(json.dumps(total,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"Ek denetim · {len(checks)} ölçüt · {len(total['ek_uyusmayan_kontroller'])} fark")


if __name__=="__main__":
    main()
