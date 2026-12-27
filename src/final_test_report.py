"""Nihai deney tablolarını, Türkçe belgeleri ve görselleri üretir."""

import shutil
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from final_detection import METRICS, group_labels
from final_repair import damaged_mask, image_source
from generate_gaps import write_csv
from prepare_final_test import MODELS, ROOT, RUNS, SEEDS
from repair_vessels import Parameters as V1, repair_vessels as repair_v1
from repair_vessels_v2 import Parameters as V2, repair_vessels as repair_v2

NAMES = dict(zip(METRICS,("mAP50","mAP50–95","Precision","Recall","F1","Yapısal ağırlıklı Recall","Yüksek önem Recall")))
LABEL = {"standart":"Standart","lambda_8":"λ=8"}


def csv(name, rows):
    write_csv(ROOT/name,rows,list(dict.fromkeys(k for row in rows for k in row)))


def save(fig,name):
    fig.savefig(ROOT/name,dpi=300,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def plots(repeat, repairs, rows, cases, boxes, protocol):
    lookup = {(r["grup"],r["metrik"]):r for r in repeat}
    fig,ax = plt.subplots(figsize=(11,4),layout="constrained")
    x = np.arange(len(METRICS))
    for i,model in enumerate(MODELS):
        records = [lookup[model,k] for k in METRICS]
        ax.bar(x+(i-.5)*.37,[r["ortalama"] for r in records],.37,label=LABEL[model],
               yerr=[r["ornek_ss"] for r in records],capsize=3)
    ax.set(xticks=x,xticklabels=[NAMES[k] for k in METRICS],ylim=(0,1),
           title="Bağımsız testte tespit başarısı · üç seed ortalaması ve örnek SS")
    ax.tick_params(axis="x",labelrotation=20)
    ax.legend()
    save(fig,"model_basari.png")
    fig,axes = plt.subplots(2,4,figsize=(12,6),layout="constrained")
    for k,ax in zip(METRICS,axes.flat):
        for model in MODELS:
            ax.plot(SEEDS,[lookup[model,k][f"seed_{seed}"] for seed in SEEDS],"o-",label=LABEL[model])
        ax.set(title=NAMES[k],xticks=SEEDS,xlabel="Seed")
        ax.grid(alpha=.2)
    axes.flat[7].axis("off")
    axes.flat[7].legend(*axes.flat[0].get_legend_handles_labels(),loc="center")
    fig.suptitle("Üç eğitim seed'inin bağımsız test sonuçları")
    save(fig,"uc_seed.png")
    labels = [f"{LABEL[r['model']]} {r['surum'].upper()}" for r in repairs]
    fig,ax = plt.subplots(figsize=(8,4),layout="constrained")
    rates = [100*r["basari_orani"] for r in repairs]
    ax.bar(labels,rates)
    for i,v in enumerate(rates):
        ax.text(i,v,f"%{v:.2f}",ha="center",va="bottom")
    ax.set(title="Bağımsız test · başarılı damar onarımları",ylabel="Pozitif parçaların yüzdesi")
    ax.margins(y=.22)
    save(fig,"onarim_basari.png")
    fig,axes = plt.subplots(2,2,figsize=(11,6),layout="constrained")
    for scale,ax in zip(("global","64","128","256"),axes.flat,strict=True):
        for i,r in enumerate(repairs):
            stats = r["ortalamalar"]["pozitif"]
            ax.plot([0,1],[100*stats[f"{prefix}_kayip_{scale}"] for prefix in ("once","sonra")],"o-",label=labels[i])
        ax.set(xticks=[0,1],xticklabels=["Önce","Sonra"],title=scale if scale=="global" else f"{scale} px yarıçap",
               ylabel="Bağlantı kaybı (%)")
    axes.flat[0].legend(fontsize=8)
    save(fig,"baglanti_kayiplari.png")
    for name,new in (("map50_95.png","lambda_optimizasyonu_dogrulama.png"),
                     ("agirlik_dagilimi.png","yapisal_egitim_agirliklari.png")):
        shutil.copy2(RUNS/"lambda_optimization"/name,ROOT/new)
    fig,ax = plt.subplots(figsize=(8,4),layout="constrained")
    ax.hist([1+2*r["S"] for r in rows if r["kutu_xyxy"] is not None],bins=25,color="#276C8F")
    ax.set(xlabel="Ortak değerlendirme ağırlığı · 1 + 2S",ylabel="Pozitif parça",
           title="Bağımsız test parçalarında yapısal ağırlık dağılımı")
    save(fig,"test_agirlik_dagilimi.png")
    examples(rows,cases,boxes,protocol)


def examples(rows,cases,boxes,protocol):
    lookup = {r["goruntu"]:r for r in rows}
    titles = {"basarili":"Başarılı onarım","basarisiz":"Başarısız onarım",
              "reddedildi":"Reddedilen onarım","tespit_yok":"Tespit yok"}
    for status,title in titles.items():
        subset = [r for r in cases if r["sonuc"]==status]
        if not subset:
            continue
        case = min(subset,key=lambda r:(r["model"]!="lambda_8",r["surum"]!="v2",r["goruntu"]))
        row = lookup[case["goruntu"]]
        photo,ref = image_source(row["kaynak"])
        damage = damaged_mask(row,ref)
        predictions = boxes[case["model"]][case["goruntu"]]
        fun,param = ((repair_v2,V2(**protocol["v2"])) if case["surum"]=="v2" else (repair_v1,V1(**protocol["v1"])))
        fixed,_ = fun(photo,damage,predictions,param)
        x,y = row["merkez_xy"]
        x0,x1 = max(0,x-85),min(ref.shape[1],x+85)
        y0,y1 = max(0,y-85),min(ref.shape[0],y+85)
        view = np.s_[y0:y1,x0:x1]
        color = np.repeat((fixed[view]*255).astype(np.uint8)[...,None],3,axis=2)
        added = (fixed & ~damage)[view]
        color[added & ref[view]] = (78,212,119)
        color[added & ~ref[view]] = (251,91,74)
        fig,axes = plt.subplots(1,5,figsize=(13,3.4),layout="constrained")
        for ax,panel,name in zip(axes,(photo[view],ref[view],damage[view],photo[view],color),
                                 ("Retina","Referans maske","Bozulmuş maske","YOLO tahmini","Onarım"),strict=True):
            ax.imshow(panel,cmap="gray",vmin=0,vmax=1 if panel.ndim==2 else None)
            ax.set_title(name)
            ax.axis("off")
        for a,b,c,d,s in predictions:
            axes[3].add_patch(Rectangle((a-x0,b-y0),c-a,d-b,fill=False,edgecolor="#ffbf00",linewidth=1.2))
        axes[3].set(xlim=(-.5,x1-x0-.5),ylim=(y1-y0-.5,-.5))
        fig.suptitle(f"{title} · {row['kaynak']} · {LABEL[case['model']]} {case['surum'].upper()}  |  yeşil: damar, kırmızı: arka plan")
        save(fig,f"ornek_{status}.png")


def outputs(rows,detection,repeat,repairs,detected,cases,subgroups,intervals):
    csv("detection_comparison.csv",detection)
    csv("repeat_test_summary.csv",repeat)
    flat = []
    for r in repairs:
        flat.append({**{k:r[k] for k in ("model","surum","seed","goruntu","pozitif","basari_orani","yanlis_ekleme_orani")},
                     **r["sonuclar"],**r["toplamlar"],
                     **{f"{scope}_{metric}":val for scope,metrics in r["ortalamalar"].items() for metric,val in metrics.items()}})
    csv("repair_comparison.csv",flat)
    csv("per_image_results.csv",[{**r,"asama":"tespit"} for r in detected]+[{**r,"asama":"onarim"} for r in cases])
    lookup = {r["goruntu"]:r for r in rows}
    by_group = defaultdict(list)
    for r in cases:
        groups = group_labels(lookup[r["goruntu"]]) if r["gt"] else (("tur","negatif"),)
        for group,label in groups:
            by_group[r["model"],r["surum"],group,label].append(r)
    for (model,version,group,label), subset in by_group.items():
        successful = sum(r["sonuc"]=="basarili" for r in subset)
        subgroups.append({"asama":"onarim","model":model,"seed":42,"surum":version,"grup":group,"deger":label,
                          "n":len(subset),"basarili":successful,"basari_orani":successful/len(subset) if subset[0]["gt"] else None,
                          "gereksiz_onarim":sum(r["sonuc"]=="gereksiz_onarim" for r in subset)})
    csv("subgroup_results.csv",subgroups)
    csv("bootstrap_confidence_intervals.csv",intervals)
    return subgroups


def pct(value):
    return "—" if value is None or not np.isfinite(value) else f"{100*value:.2f}"


def documents(report):
    detection,repeat,repairs,intervals = (report[k] for k in ("tespit","tekrar","onarim","bootstrap"))
    ds,leak = report["veri"],report["sizinti"]
    lines = ["# Bağımsız FIVES test bulguları","",
             f"{ds['used_sources']} resmî kaynaktan {ds['records']} parça üretildi. 600 normal, 600 dallanma yakını ve 200 negatif. "
             f"Üretimde {ds['rejections']} aday reddedildi.",
             f"Eğitimle birebir RGB örtüşmesi {len(leak['cross_split_exact_rgb_excluded'])}. "
             f"Test içindeki birebir görüntüler {leak['test_duplicate_groups']} aynı bootstrap kümesine alındı. "
             f"Hasta düzeyinde ayrım doğrulanamadı. Bootstrap'ta {leak['independent_rgb_clusters']} küme kullanıldı.","",
             "## Altı checkpoint üzerinde tespit","",
             "| Model | Seed | mAP50 | mAP50–95 | Precision | Recall | F1 | Ağırlıklı Recall | Yüksek önem Recall | TP / FP / FN |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in detection:
        values = " | ".join(pct(r[k]) for k in METRICS)
        lines.append(f"| {LABEL[r['model']]} | {r['seed']} | {values} | {r['tp']} / {r['fp']} / {r['fn']} |")
    lines += ["","## Seed ortalaması ve eşleştirilmiş farklar","",
              "Oranlar yüzde, farklar yüzde puandır. ± üç seed'in örnek standart sapmasıdır. "
              "GA, sabit checkpoint'lerle test örneklemesinin belirsizliğini gösterir.","",
              "| Ölçüt | Standart | λ=8 | Eşleştirilmiş fark ± SS | %95 GA |",
              "|---|---:|---:|---:|---:|"]
    table = {(r["grup"],r["metrik"]):r for r in repeat}
    for k in METRICS:
        records = [table[g,k] for g in (*MODELS,"lambda_8 - standart")]
        ci = next(r for r in intervals if r["asama"]=="tespit" and "ortalaması" in r["karsilastirma"] and r["metrik"]==k)
        vals = [f"{pct(r['ortalama'])} ± {pct(r['ornek_ss'])}" for r in records]
        lines.append(f"| {NAMES[k]} | {' | '.join(vals)} | [{pct(ci['ga95_alt'])}, {pct(ci['ga95_ust'])}] |")
    lines += ["","## Seed 42 tam maske onarımı","",
              "| Model / onarım | Başarılı (%) | Başarısız | Reddedildi | Tespit yok | Yanlış köprü | Belirsiz | Negatif onarımı | Geri kazanılan piksel | Yanlış ekleme (%) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in repairs:
        state,sums = r["sonuclar"],r["toplamlar"]
        lines.append(f"| {LABEL[r['model']]} {r['surum'].upper()} | {state['basarili']} ({pct(r['basari_orani'])}) | "
                     f"{state['basarisiz']} | {state['reddedildi']} | {state['tespit_yok']} | {sums['yanlis_baglanti']} | "
                     f"{sums['belirsiz_baglanti']} | {state['gereksiz_onarim']} | {sums['geri_kazanilan']} | {pct(r['yanlis_ekleme_orani'])} |")
    lines += ["","| Model / onarım | Dice önce → sonra (%) | clDice önce → sonra (%) | Global kayıp önce → sonra (%) |",
              "|---|---:|---:|---:|"]
    for r in repairs:
        m = r["ortalamalar"]["pozitif"]
        vals = " | ".join(f"{pct(m[f'once_{k}'])} → {pct(m[f'sonra_{k}'])}" for k in ("dice","cldice","kayip_global"))
        lines.append(f"| {LABEL[r['model']]} {r['surum'].upper()} | {vals} |")
    lines += ["","Başarı için pozitif parçada en az bir referans damar pikselinin geri kazanılması, global bağlantı kaybının azalması "
              "ve yanlış veya belirsiz referans köprüsünün bulunmaması gerekir. Farklı referans bileşenlerindeki uçlar yanlış köprü, "
              "referans dışına düşen uç belirsiz bağlantıdır. Bu iki boyutlu ölçüt aynı bileşen içindeki yanlış kısa yolları ve "
              "anatomik bağlantı doğruluğunu kesin olarak belirleyemez.",
              "512 × 512 parça tahminleri tam maskeye taşındı. Dice, clDice ve bağlılık tam maskede ölçüldü. Yerel kayıp için "
              "64, 128 ve 256 px yarıçapta örneklenen iskelet noktaları kullanıldı. Negatif parçalarda yerel kayıp tanımsızdır.","",
              "## Ölçülen kazanımlar ve kayıplar",""]
    for r in intervals:
        if (r["asama"]=="tespit" and "ortalaması" in r["karsilastirma"]) or (r["asama"]=="onarim" and r["metrik"]=="basari_orani"):
            name = NAMES.get(r["metrik"],"Onarım başarısı")
            lines.append(f"- {r['karsilastirma']} · {name} farkı {pct(r['fark'])} yüzde puan, "
                         f"%95 GA [{pct(r['ga95_alt'])}, {pct(r['ga95_ust'])}].")
    lines += ["","Deney kontrollü tekli kopuklukları kapsar. Doğal segmentasyon hatalarına, birden fazla eşzamanlı kopukluğa "
              "ve klinik kullanıma ilişkin performans bu deneyle doğrulanmadı. Alt grup sonuçları betimseldir. "
              "Çoklu karşılaştırma düzeltmesi uygulanmadı.",
              "Alt gruplar için subgroup_results.csv, karar gerekçeleri için repair_decisions.json ve tam topoloji ölçümleri için repair_comparison.csv dosyalarına bakın.",""]
    (ROOT/"final_results.md").write_text("\n".join(lines),encoding="utf-8")

    stages = [
        "# Retina damar onarımı · deney özeti","",
        "1. **Veri ve denetim.** FIVES Figshare sürümü 1 (DOI 10.6084/m9.figshare.19688169.v1). Resmî 600 eğitim ve 200 test "
        "kaynağında dosya bütünlüğü ile görüntü ve damar maskesi eşleşmeleri denetlendi.",
        "2. **Topoloji.** Zhang–Suen ile damar iskeleti çıkarıldı. 8-komşulukta bir komşu uç nokta, üç veya daha fazla komşu "
        "dallanma adayıdır. Bitişik adaylar gruplandı. İki boyutlu kesişimler anatomik dallanma ile karışabilir.",
        "3. **Kontrollü kopukluklar.** Normal damarda ve dallanma yakınında damar kalınlığına göre üç kesi büyüklüğü kullanıldı. "
        "Başarısız adaylar kaydedildi. Kopukluk etkisi global ve 64, 128, 256 piksel yerel ölçekte incelendi.",
        "4. **Yapısal önem.** Bağlantı kaybı referansta bağlı olup kesiden sonra ayrılan iskelet noktası çiftlerinin oranıdır. "
        "Aynı konumdaki boyutlar sabit referans noktalarıyla kıyaslandı. S dört kaybın ortalamasıdır. Eğitimde ham ağırlık "
        "1 + λS, ortak değerlendirmede 1 + 2S; yüksek önem sınırı S ≥ 0,32336.",
        "5. **Ayrım ve temsil.** İki boş maske hariç 480 eğitim ve 118 doğrulama kaynağı kullanıldı. 512 × 512 parçalar "
        "kaynak ayrımından sonra çıkarıldı. PNG kanalları retina yeşil, retina gri ve bozulmuş maskedir. YOLO etiketi tek gap "
        "kutusu veya boş negatif etikettir. Yapısal üstveri ayrı tutulur.",
        "6. **Eğitim ve model seçimi.** Ortak COCO başlangıcı, 50 epoch, batch 8, AdamW, BF16 ve eşlenmiş artırma ayarları. "
        "λ=0/2/4/8 doğrulama karşılaştırmasında mAP50–95 ölçütüne göre λ=8 seçildi. Standart ve λ=8 için seed 42, 43, 44 kullanıldı.",
        "7. **Onarım.** V1 doğrusal adayları kullanır. V2 yön duyarlı eğrileri ve görüntüye duyarlı kalınlığı ekler. Mesafe, yön, "
        "kalınlık, lokal görüntü kanıtı ve diğer damarlara temas denetlenir. Ayarlar bağımsız testten önce donduruldu. "
        "Referans maske ve gerçek kesi merkezi yalnızca ölçümde kullanıldı.",
        "8. **Bağımsız test.** Aynı 1.400 test parçası altı checkpoint ile değerlendirildi. P/R/F1 için güven ≥0,25, IoU ≥0,50. "
        "mAP için standart Ultralytics protokolü ve 0,001 aday tabanı. Seed 42 kutuları dört onarım kombinasyonuna verildi. "
        "Eşleştirilmiş kaynak bootstrap'ı 10.000 tekrar, seed 42.",
        "9. **Sınırlılıklar.** Hasta bazlı ayrım doğrulanamadı. Aynı RGB kaynakları bootstrap'ta tek kümede işlendi. Bootstrap "
        "eğitim seed değişkenliğini içermez. Referans bileşenleri anatomik doğruluğu kesin olarak belirlemez. Kontrollü kopukluklar "
        "doğal hataların dağılımını temsil etmeyebilir.","",
        "Nihai sayısal bulgular final_results.md, dosya yolları ve özet değerleri final_manifest.json dosyasındadır.",""]
    (ROOT/"final_experiment_summary.md").write_text("\n".join(stages),encoding="utf-8")
