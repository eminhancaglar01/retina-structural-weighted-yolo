"""Tamamlanmış çap tekrarlarının ölçüm kayıtlarını ve eşleştirilmiş etkilerini denetler."""

import csv
from math import isclose

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate_diameter_repeats import (
    ALL_SEEDS, DEST, LABELS, METRICS, METRIC_LABELS, MODELS, archived_standard_and_lambda,
    read_archived, ready_runs, summarize, validation_data,
)
from evaluate_lambda_optimization import provenance
from generate_gaps import write_csv, write_json
from train_baseline_yolo26 import OUTPUT as BASELINE, load_json, loss_rows, sha256
from train_diameter_yolo import OUTPUT, VARIANTS, training_path
from train_structural_yolo import experiment_inputs


REVIEW = DEST.parent/"review"
COLORS = ("#586879","#17766c","#b16b27","#774990")


def same(a,b):
    if isinstance(b,(float,int)):
        return isclose(float(a),b,rel_tol=0,abs_tol=1e-12)
    return a==b


def check_csv(path,expected):
    with path.open(encoding="utf-8-sig",newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows)==len(expected),path
    assert all(left.keys()==right.keys() and all(same(left[k],v) for k,v in right.items())
               for left,right in zip(rows,expected,strict=True)),path


def verify():
    saved = load_json(DEST/"sonuclar.json")
    assert (saved["split"],saved["rol"],saved["seedler"],saved["parca"],saved["pozitif"],saved["negatif"],
            saved["ince_n"],saved["guven"],saved["iou"],saved["ortak_agirlik"],saved["sample_std_ddof"])==(
                "val","geliştirme",list(ALL_SEEDS),826,708,118,258,.25,.50,"1 + 2S",1)
    positives = validation_data()
    records = archived_standard_and_lambda(positives)
    ready,missing = ready_runs()
    assert len(ready)==4 and not missing,missing
    reproduction,settings = experiment_inputs()
    reference = loss_rows(BASELINE/"main")
    checks = []
    for model,seed,run in [*((m,42,training_path(m)) for m in VARIANTS),*ready]:
        _,audit = provenance(run,settings,reference,reproduction["initial_sha256"],seed=seed,allow_resume=True)
        assert audit==saved["yeni_cap_checkpoint_denetimleri"][f"{model}/seed_{seed}"]
        assert (run/"weights/last.pt").is_file()
        folder = (OUTPUT/"evaluation" if seed==42 else DEST)/model/f"seed_{seed}"
        records.append(read_archived(folder,audit,positives,model,seed))
        checks.append({"model":model,"seed":seed,"epoch":audit["epochs"],"en_iyi_epoch":audit["best_epoch"],
                       "sure_s":audit["training_seconds"],"best_sha256":audit["best_sha256"],
                       "results_sha256":audit["results_sha256"],"args_sha256":audit["args_sha256"],
                       "optimizer":audit["optimizer"],"lr_eslesti":audit["epoch_learning_rates_equal"],
                       "last_mevcut":True,"degerlendirme_sha256":sha256(folder/"sonuclar.json")})
    for current,expected in zip(records,saved["seed_sonuclari"],strict=True):
        for key,value in current.items():
            if key!="kaynak":
                assert same(value,expected[key]),(current["model"],current["seed"],key)
    means,paired,factors = summarize(records)
    for name,key,values in (("seed_sonuclari","seed_sonuclari",saved["seed_sonuclari"]),
                            ("model_ozetleri","ozet",means),("eslesmis_farklar","eslesmis",paired),
                            ("faktor_etkileri","faktorler",factors)):
        check_csv(DEST/f"{name}.csv",values)
        assert all(all(same(old[k],v) for k,v in new.items())
                   for old,new in zip(saved[key],values,strict=True)),key
    return saved,checks


def plots(result):
    measures = result["seed_sonuclari"]
    fig,axes = plt.subplots(2,4,figsize=(14,6.5),layout="constrained")
    for metric,ax in zip(METRICS,axes.flat):
        for model,color in zip(MODELS,COLORS,strict=True):
            values = {r["seed"]:r[metric]*(1 if metric=="fp" else 100) for r in measures if r["model"]==model}
            ax.plot(ALL_SEEDS,[values[s] for s in ALL_SEEDS],"o-",color=color,label=LABELS[model],linewidth=1.5)
        ax.set(title=METRIC_LABELS[metric],xticks=ALL_SEEDS,xlabel="Seed",ylabel="Kutu" if metric=="fp" else "%")
        ax.grid(alpha=.22)
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(),loc="center")
    fig.suptitle("Dört model ailesi · geliştirme doğrulamasında seed bazında ölçümler")
    fig.savefig(REVIEW/"seed_karsilastirmasi.png",dpi=275)
    plt.close(fig)

    fig,axes = plt.subplots(1,3,figsize=(14,4.9),layout="constrained")
    terms = {"yapisal_etki_cap_yokken":"Yapısal önem · çap kapalı", "yapisal_etki_cap_varken":"Yapısal önem · çap açık",
             "cap_etkisi_yapi_yokken":"Çap · yapısal önem kapalı", "cap_etkisi_yapi_varken":"Çap · yapısal önem açık",
             "yapi_x_cap_etkilesimi":"Yapı × çap etkileşimi"}
    for ax,metric in zip(axes,("thin_recall","f1","fp"),strict=True):
        lookup = {r["kontrast"]:r for r in result["faktorler"] if r["olcut"]==metric}
        x = np.arange(len(terms))
        for i,s in enumerate(ALL_SEEDS):
            ax.scatter([lookup[k][f"seed_{s}"] for k in terms],x+(i-1)*.16,label=f"Seed {s}",color=COLORS[i])
        ax.scatter([lookup[k]["ortalama"] for k in terms],x,marker="D",color="#252525",s=23,label="Ortalama")
        ax.axvline(0,color="#555",linestyle="--",linewidth=1)
        ax.set(yticks=x,yticklabels=terms.values() if ax is axes[0] else [],
               title=METRIC_LABELS[metric],xlabel="Fark (kutu)" if metric=="fp" else "Fark (yüzde puan)")
        ax.invert_yaxis()
    axes[2].legend(fontsize=8)
    fig.suptitle("Aynı seed içinde farklar · negatif FP farkı daha az hatalı kutu demektir")
    fig.savefig(REVIEW/"faktor_etkileri.png",dpi=275)
    plt.close(fig)


def main():
    result,checks = verify()
    REVIEW.mkdir(exist_ok=False)
    write_csv(REVIEW/"egitim_denetimi.csv",checks,list(checks[0]))
    write_json(REVIEW/"teknik_denetim.json",{"tamamlanan_tekrar":4,"karsilastirilan_model_seed":12,
               "agirlik_ve_ayarlar_seed42_ile_dogrulandi":True,"csv_json_ve_istatistikler_eslesti":True,
               "checkpoint_ve_egitim_sha256_dogrulandi":True,"yeni_egitim":False,"yeni_cikarim":False,
               "resmi_test":False,"egitim_denetimi":checks})
    plots(result)
    print(f"Dört tekrar 50 epoch · 12 sonuç · CSV/JSON tutarlı · {REVIEW}")


if __name__=="__main__":
    main()
