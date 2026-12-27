"""Ortak doğrulama kümesinde güven eşiklerinin işletim noktalarını karşılaştırır."""

from pathlib import Path
from statistics import stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from capture_confidence_validation import FIXED_CONF, MIN_CONF, MODELS, ROOT, SEEDS
from generate_gaps import write_csv, write_json
from train_baseline_yolo26 import load_json, sha256


RATES = ("precision","recall","f1","weighted_recall")
COUNTS = ("tp","fp","fn")
TARGETS = (.95,.97,.98,.99,.995,1.)
COLORS = {"standart":"#245783","lambda_8":"#a64230"}


def sweep(scores, hits, hit_weights, thresholds, ground_truths, total_weight):
    """Eşit güvenleri birlikte kabul ederek bütün eşikleri tek sıralamadan ölçer."""
    order = np.argsort(-scores,kind="stable")
    count = np.searchsorted(-scores[order],-thresholds,side="right")
    tp = np.r_[0,np.cumsum(hits[order])][count]
    unweighted = np.divide(tp,count,out=np.zeros(len(tp),dtype=float),where=count>0)
    return {"tp":tp,"fp":count-tp,"fn":ground_truths-tp,"precision":unweighted,"recall":tp/ground_truths,
            "f1":2*tp/(count+ground_truths),
            "weighted_recall":np.r_[0.,np.cumsum(hit_weights[order])][count]/total_weight}


def optimum(values):
    # Eşikler azalan sırada. Tam eşit F1'de en yüksek güven eşiği seçilir.
    return int(np.flatnonzero(np.isclose(values,values.max(),rtol=0,atol=1e-12))[0])


def similar_recall(values,target):
    distance = np.abs(values["recall"]-target)
    candidates = np.flatnonzero(np.isclose(distance,distance.min(),rtol=0,atol=1e-12))
    precision = values["precision"][candidates]
    return int(candidates[np.flatnonzero(np.isclose(precision,precision.max(),rtol=0,atol=1e-12))[0]])


def records_row(values,index,thresholds):
    return {"confidence":float(thresholds[index]),**{key:a[index].item() for key,a in values.items()}}


def save_rows(name,rows):
    write_csv(ROOT/name,rows,list(dict.fromkeys(k for r in rows for k in r)))


def chart(figure,name):
    figure.savefig(ROOT/name,dpi=300,bbox_inches="tight",facecolor="white")
    plt.close(figure)


def plots(series,families,thresholds,per_seed,common,fixed):
    for kind,title,xlabel,ylabel in (
        ("pr","Doğrulama Precision–Recall eğrileri","Recall","Precision"),
        ("f1","Doğrulama F1–güven eğrileri","Güven eşiği","F1"),
    ):
        fig,axes = plt.subplots(2,3,figsize=(13,7),layout="constrained")
        for i,model in enumerate(MODELS):
            for j,seed in enumerate(SEEDS):
                ax = axes[i,j]
                values = series[model,seed]
                row = next(r for r in per_seed if (r["model"],r["seed"],r["politika"])==(model,seed,"seed_en_iyi"))
                if kind=="pr":
                    hit = values["tp"]+values["fp"]>0
                    ax.plot(values["recall"][hit],values["precision"][hit],color=COLORS[model],linewidth=1.6)
                    x,y = values["recall"][fixed],values["precision"][fixed]
                    xx,yy = row["recall"],row["precision"]
                else:
                    ax.step(thresholds[::-1],values["f1"][::-1],where="pre",color=COLORS[model],linewidth=1.5)
                    x,y = FIXED_CONF,values["f1"][fixed]
                    xx,yy = row["confidence"],row["f1"]
                ax.scatter(x,y,marker="o",facecolors="white",edgecolors="#20252b",label="0,25",zorder=3)
                ax.scatter(xx,yy,marker="D",color="#2f7d53",label="Seed en iyi F1",zorder=4)
                ax.set(title=f"{MODELS[model]} · seed {seed}",xlabel=xlabel,ylabel=ylabel,
                       xlim=(0,1.004),ylim=(0,1.004))
                ax.grid(alpha=.20)
        axes[0,0].legend(fontsize=8,loc="best")
        basename = "precision_recall" if kind=="pr" else "f1_confidence"
        fig.suptitle(title)
        fig.savefig(ROOT/f"{basename}.png",dpi=300,bbox_inches="tight",facecolor="white")
        for i,model in enumerate(MODELS):
            for j,seed in enumerate(SEEDS):
                ax = axes[i,j]
                if kind=="pr":
                    values = series[model,seed]
                    high = values["recall"]>=.94
                    low_p = values["precision"][high].min()
                    ax.set(xlim=(.94,1.002),ylim=(max(0,min(.94,low_p-.012)),1.004))
                else:
                    ax.set(ylim=(.90,1.004))
        fig.suptitle(title+(" · Recall ≥0,94 ayrıntısı" if kind=="pr" else " · üst F1 aralığı"))
        chart(fig,f"{basename}_ayrinti.png")
    fig,ax = plt.subplots(figsize=(9,4.5),layout="constrained")
    for model,values in families.items():
        ax.step(thresholds[::-1],values["f1"][::-1],where="pre",color=COLORS[model],label=MODELS[model])
        row = next(r for r in common if r["model"]==model and r["politika"]=="aile_ortak_en_iyi")
        ax.scatter(row["confidence"],row["f1"],marker="D",color=COLORS[model],zorder=3)
    ax.axvline(FIXED_CONF,linestyle="--",color="#4f5358",label="Mevcut 0,25 eşiği")
    ax.set(xlabel="Ortak güven eşiği",ylabel="Üç seed ortalama F1",ylim=(.9,1.004),xlim=(0,1),
           title="Model ailesi için tek güven eşiği · doğrulama")
    ax.grid(alpha=.2)
    ax.legend()
    chart(fig,"aile_ortak_f1.png")


def fmt(x,digits=2):
    return f"{x:.{digits}f}".replace(".",",")


def report(per_seed,common,paired,threshold_count):
    lines = ["# YOLO26n doğrulama güven eşiği analizi","",
             "Altı checkpoint, mevcut 826 doğrulama parçasında değerlendirildi. Kümede 708 kopukluk ve 118 negatif parça "
             "vardı. Eşleştirmede IoU ≥0,50 kullanıldı ve güveni eşiğe eşit veya daha yüksek tahminler kabul edildi. "
             "Önceki kayıtlar düşük güven adaylarını "
             "parça düzeyinde eksiksiz içermediği için altı checkpoint ile aynı doğrulama çıkarımı yeniden yapıldı. "
             "0,25 sonuçları ve standart mAP değerleri önceki doğrulama kayıtlarıyla eşleşti.","",
             f"{format(threshold_count, ',').replace(',', '.')} aday eşik tarandı. Ağın aday çıkarım tabanı 0,001. "
             "Tablolardaki eşikler yuvarlanmıştır. CSV ve JSON dosyaları tam değeri içerir. Her görüntüde güven sırasına "
             "göre bire bir eşleştirme yapıldı. Eşit güvenli tahminler birlikte kabul edildi. En iyi F1 eşitse en yüksek "
             "eşik seçildi. Aile eşiği üç seed F1 değerinin aritmetik ortalamasını en büyük yapan tek eşiktir. "
             "Ağırlıklı Recall, bulunan nesnelerdeki ortak 1 + 2S ağırlığı toplamının 708 gerçek nesnenin ağırlık toplamına oranıdır.",
             "",
             "## Seed bazında mevcut ve optimize edilen eşik","",
             "| Model | Seed | Eşik türü | Güven | Precision % | Recall % | F1 % | Ağırlıklı Recall % | TP / FP / FN |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    policy = {"sabit_025":"Sabit 0,25","seed_en_iyi":"Seed en iyi","aile_ortak_en_iyi":"Aile ortak en iyi"}
    for r in per_seed:
        rates = " | ".join(fmt(r[k]*100) for k in RATES)
        lines.append(f"| {MODELS[r['model']]} | {r['seed']} | {policy[r['politika']]} | {fmt(r['confidence'],6)} | "
                     f"{rates} | {r['tp']} / {r['fp']} / {r['fn']} |")
    lines += ["","## Üç seed için tek ortak eşik","",
              "| Model | Eşik türü | Güven | Ort. Precision % | Ort. Recall % | Ort. F1 % | Ort. ağırlıklı Recall % |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for r in common:
        rates = " | ".join(fmt(r[k]*100) for k in RATES)
        lines.append(f"| {MODELS[r['model']]} | {policy[r['politika']]} | {fmt(r['confidence'],6)} | {rates} |")
    lines += ["","## Benzer Recall düzeylerinde Precision","",
              "Her hedefe gerçekleşen Recall farkı en küçük nokta seçildi. Eşit uzaklıkta önce daha yüksek Precision, "
              "sonra daha yüksek güven eşiği tercih edildi. Aşağıdaki aile satırlarında her model ailesi kendi üç seed’i için "
              "tek bir eşik kullanır. Seed bazındaki sonuçlar aynı CSV’de yer alır.","",
              "| Hedef Recall % | Standart Recall % | λ=8 Recall % | Standart Precision % | λ=8 Precision % |",
              "|---:|---:|---:|---:|---:|"]
    for r in paired:
        if r["duzey"]=="aile":
            lines.append("| "+" | ".join(fmt(r[k]*100) for k in ("hedef_recall","standart_recall","lambda_8_recall",
                                                                 "standart_precision","lambda_8_precision"))+" |")
    lines += ["","## Yorum",""]
    for model in MODELS:
        base,best = [r for r in common if r["model"]==model]
        lines.append(f"- {MODELS[model]} için ortak eşik ortalama F1’i {fmt(100*(best['f1']-base['f1']))} yüzde puan "
                     f"değiştirdi. Precision farkı {fmt(100*(best['precision']-base['precision']))}, "
                     f"Recall farkı {fmt(100*(best['recall']-base['recall']))} yüzde puan.")
    fixed = [r for r in common if r["politika"]=="sabit_025"]
    best = [r for r in common if r["politika"]=="aile_ortak_en_iyi"]
    lines.append(f"- λ=8 eksi standart ortalama F1 farkı 0,25’te {fmt(100*(fixed[1]['f1']-fixed[0]['f1']))}, "
                 f"ailenin ayrı ayrı seçilen eşiklerinde {fmt(100*(best[1]['f1']-best[0]['f1']))} yüzde puan.")
    for seed in SEEDS:
        examples = [r for r in paired if r["seed"]==seed and r["precision_fark_pp"] < -1e-12
                    and abs(r["gercek_recall_farki_pp"]) < 1e-12]
        if examples:
            r = examples[-1]
            lines.append(f"- Seed {seed}’te aynı %{fmt(100*r['standart_recall'])} Recall düzeyinde "
                         f"standart modelin Precision değeri %{fmt(100*r['standart_precision'])}, "
                         f"λ=8’in değeri %{fmt(100*r['lambda_8_precision'])}.")
    lines += ["","Eşik seçimi yalnızca hangi tahminlerin kabul edildiğini değiştirir. Öğrenilmiş ağırlıklar ve tahminlerin "
              "güven sırası aynı kalır. Bu nedenle eşik ayarıyla elde edilen F1 değişimi eğitimden gelen değişimden ayrı "
              "değerlendirilmelidir. Eşik aynı doğrulama verisiyle seçildiğinden bu kazanç bağımsız test kanıtı sayılmaz. "
              "Projenin 0,25 ana protokolü ve bağımsız test kayıtları korundu.","",
              "[Seed işletim noktaları](seed_operating_points.csv) · [Aile eşikleri](family_operating_points.csv) · "
              "[Benzer Recall karşılaştırması](matched_recall_precision.csv) · [Sayısal özet](confidence_report.json) · "
              "[PR eğrileri](precision_recall.png) · [F1 eğrileri](f1_confidence.png)",""]
    (ROOT/"rapor.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    protocol = load_json(ROOT/"capture_protocol.json")
    checks = load_json(ROOT/"capture_checks.json")
    rows = load_json(ROOT/"validation_rows.json")
    weights = np.array([1+2*r["S"] if r["kutu_xyxy"] is not None else 0 for r in rows])
    samples = {}
    for r in checks:
        key = (r["model"],r["seed"])
        path = ROOT/"predictions"/f"{key[0]}_{key[1]}.npz"
        assert load_json(path.with_suffix(".json"))["npz_sha256"]==sha256(path)
        with np.load(path) as a:
            ids,scores,matched = (a[k] for k in ("image","confidence","tp"))
        assert len(np.unique(ids[matched]))==int(matched.sum()) and (weights[ids[matched]]>0).all()
        assert np.isfinite(scores).all() and ((scores>=MIN_CONF)&(scores<=1)).all()
        samples[key] = (scores,matched,weights[ids]*matched)
    thresholds = np.unique(np.concatenate([np.array([1.,FIXED_CONF,MIN_CONF]),*(v[0] for v in samples.values())]))[::-1]
    fixed = int(np.flatnonzero(thresholds==FIXED_CONF)[0])
    series = {key:sweep(*v,thresholds,708,weights.sum()) for key,v in samples.items()}
    families = {m:{k:np.mean([series[m,s][k] for s in SEEDS],axis=0) for k in (*COUNTS,*RATES)} for m in MODELS}
    common = []
    per_seed = []
    trace = []
    family_trace = []
    for model in MODELS:
        family = families[model]
        shared = optimum(family["f1"])
        for policy,i in (("sabit_025",fixed),("aile_ortak_en_iyi",shared)):
            common.append({"model":model,"politika":policy,**records_row(family,i,thresholds),
                           **{f"{k}_ornek_ss":stdev(series[model,s][k][i].item() for s in SEEDS) for k in RATES}})
        family_trace.extend({"model":model,**records_row(family,i,thresholds)} for i in range(len(thresholds)))
        for seed in SEEDS:
            values = series[model,seed]
            best = optimum(values["f1"])
            reference = next(r for r in checks if (r["model"],r["seed"])==(model,seed))
            for k in (*COUNTS,*RATES):
                assert np.isclose(values[k][fixed],reference[k],rtol=0,atol=1e-12)
            scores,hit,weighted = samples[model,seed]
            for i in (fixed,best,shared):
                keep = scores>=thresholds[i]
                assert values["tp"][i]==hit[keep].sum() and values["fp"][i]==keep.sum()-hit[keep].sum()
                assert np.isclose(values["weighted_recall"][i],weighted[keep].sum()/weights.sum(),rtol=0,atol=1e-12)
            for policy,i in (("sabit_025",fixed),("seed_en_iyi",best),("aile_ortak_en_iyi",shared)):
                per_seed.append({"model":model,"seed":seed,"politika":policy,**records_row(values,i,thresholds),
                                 **{f"{k}_fark_pp":100*(values[k][i]-values[k][fixed]) for k in RATES}})
            trace.extend({"model":model,"seed":seed,**records_row(values,i,thresholds)}
                         for i in range(len(thresholds)))
    paired = []
    for label,seed in (("aile",None),*(("seed",s) for s in SEEDS)):
        for target in TARGETS:
            result = {"duzey":label,"seed":seed,"hedef_recall":target}
            for model in MODELS:
                groups = families[model] if seed is None else series[model,seed]
                i = similar_recall(groups,target)
                result.update({f"{model}_{k}":v for k,v in records_row(groups,i,thresholds).items()})
            result["precision_fark_pp"] = 100*(result["lambda_8_precision"]-result["standart_precision"])
            result["gercek_recall_farki_pp"] = 100*(result["lambda_8_recall"]-result["standart_recall"])
            paired.append(result)
    for name,table in (("seed_operating_points.csv",per_seed),("family_operating_points.csv",common),
                       ("matched_recall_precision.csv",paired),("threshold_curves.csv",trace),
                       ("family_threshold_curves.csv",family_trace)):
        save_rows(name,table)
    plots(series,families,thresholds,per_seed,common,fixed)
    assert all(sha256(Path(path))==digest for path,digest in protocol["val_hashes"].items())
    write_json(ROOT/"confidence_report.json",{"split":protocol["split"],"validation_images":len(rows),
               "iou":protocol["iou"],"fixed_confidence":FIXED_CONF,"min_confidence":MIN_CONF,
               "threshold_count":len(thresholds),"weight_denominator":float(weights.sum()),
               "seed_operating_points":per_seed,"family_operating_points":common,"matched_recall":paired,
               "historical_validation_parity":checks,"inputs_verified":len(protocol["val_hashes"])})
    report(per_seed,common,paired,len(thresholds))
    print(f"Güven eşiği analizi tamamlandı · {len(thresholds)} eşik",flush=True)


if __name__=="__main__":
    main()
