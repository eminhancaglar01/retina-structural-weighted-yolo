"""Tamamlanan rastgele kontrol koşularını doğrular ve sonuç grafikleri üretir."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate_diameter_repeats import LABELS, METRICS, METRIC_LABELS, read_archived, validation_data
from evaluate_random_weight_control import CONTROL, DEST, FAMILIES, aggregate, control_runs
from evaluate_lambda_optimization import provenance
from generate_gaps import write_csv, write_json
from report_diameter_repeat_results import check_csv, same
from train_baseline_yolo26 import OUTPUT as BASELINE, load_json, loss_rows
from train_random_weight_control import ROOT, SEEDS, inputs, locked_mapping


REVIEW = ROOT/"review"


def plots(result):
    families = {**LABELS,CONTROL:"Rastgele kontrol"}
    colors = ("#677888","#17766c","#b16830","#714a8d","#303035")
    fig,axes = plt.subplots(2,4,figsize=(14,7),layout="constrained")
    for metric,ax in zip(METRICS,axes.flat):
        for model,color in zip(FAMILIES,colors,strict=True):
            rows = sorted((r for r in result["seed_sonuclari"] if r["model"]==model),key=lambda r:r["seed"])
            ax.plot(SEEDS,[r[metric]*(1 if metric=="fp" else 100) for r in rows],"o-",color=color,
                    label=families[model],linewidth=1.6)
        ax.set(title=METRIC_LABELS[metric],xticks=SEEDS,xlabel="Seed",ylabel="Kutu" if metric=="fp" else "%")
        ax.grid(alpha=.2)
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(),loc="center",fontsize=9)
    fig.suptitle("Beş model ailesi · geliştirme doğrulaması")
    fig.savefig(REVIEW/"bes_aile_seed_grafigi.png",dpi=275)
    plt.close(fig)

    differences = {r["olcut"]:r for r in result["eslesmis"] if (r["referans"],r["model"])==("lambda_8",CONTROL)}
    fig,axes = plt.subplots(1,2,figsize=(10.5,4.4),gridspec_kw={"width_ratios":[3,1]},layout="constrained")
    for ax,keys in zip(axes,(METRICS[:-1],("fp",)),strict=True):
        y = np.arange(len(keys))
        for i,seed in enumerate(SEEDS):
            ax.scatter([differences[k][f"seed_{seed}"] for k in keys],y+(i-1)*.18,label=f"Seed {seed}")
        ax.scatter([differences[k]["ortalama"] for k in keys],y,s=25,marker="D",color="#222",label="Ortalama")
        ax.axvline(0,color="#50555a",linestyle="--")
        ax.set(yticks=y,yticklabels=[METRIC_LABELS[k] for k in keys],
               xlabel="Fark (kutu)" if keys==("fp",) else "Fark (yüzde puan)")
        ax.invert_yaxis()
    axes[0].legend(loc="lower left",fontsize=8)
    fig.suptitle("Rastgele kontrol eksi konuma bağlı λ=8")
    fig.savefig(REVIEW/"eslesmis_kontrol_farklari.png",dpi=275)
    plt.close(fig)


def main():
    result = load_json(DEST/"sonuclar.json")
    assert (result["split"],result["guven"],result["iou"],result["parca"])==("val",.25,.50,826)
    values = inputs()
    manifest,weights = locked_mapping(values)
    ready,missing = control_runs(values,manifest,weights)
    assert len(ready)==3 and not missing
    positives = validation_data()
    reproduction,settings,*_ = values
    reference = loss_rows(BASELINE/"main")
    checks = []
    for seed,run in ready:
        _,fact = provenance(run,settings,reference,reproduction["initial_sha256"],seed=seed,allow_resume=True)
        assert fact==result["checkpoint_denetimleri"][f"seed_{seed}"]
        assert (run/"weights/last.pt").is_file()
        row = read_archived(DEST/CONTROL/f"seed_{seed}",fact,positives,CONTROL,seed)
        original = next(r for r in result["seed_sonuclari"] if (r["model"],r["seed"])==(CONTROL,seed))
        assert all(same(v,original[k]) for k,v in row.items() if k!="kaynak")
        checks.append({"seed":seed,"epoch":fact["epochs"],"en_iyi_epoch":fact["best_epoch"],
                       "sure_s":fact["training_seconds"],"best_sha256":fact["best_sha256"],
                       "results_sha256":fact["results_sha256"],"args_sha256":fact["args_sha256"]})
    summaries,differences = aggregate(result["seed_sonuclari"])
    assert summaries==result["ozet"] and differences==result["eslesmis"]
    for name,items in (("seed_sonuclari.csv",result["seed_sonuclari"]),("model_ozetleri.csv",summaries),
                       ("eslesmis_farklar.csv",differences)):
        check_csv(DEST/name,items)
    write_csv(REVIEW/"egitim_denetimi.csv",checks,list(checks[0]))
    write_json(REVIEW/"sonuc_denetimi.json",{"tamamlanan_kontrol":3,"epoch":50,"model_seed":15,
               "mapping_sha256":manifest["files"]["site_mapping.json"],"csv_json_eslesti":True,
               "seed_tespit_ve_checkpoint_eslesti":True,"train":checks})
    plots(result)
    print(f"15 sonuç ve üç kontrol checkpoint’i doğrulandı · {REVIEW}")


if __name__=="__main__":
    main()
