"""Dondurulmuş permütasyonda ağırlık dağılımını ve konum düzeyi ilişkileri ölçer."""

from math import fsum

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

from generate_gaps import write_csv, write_json
from train_baseline_yolo26 import load_json
from train_random_weight_control import LOCK, ROOT, SEEDS, inputs, locked_mapping, make_plan, prepared_path


def main():
    values = inputs()
    manifest,weights = locked_mapping(values)
    assert all(load_json(prepared_path(s)/"experiment.json")==make_plan(s,values,manifest) for s in SEEDS)
    pairs = load_json(LOCK/"site_mapping.json")
    stats = []
    for feature in ("gercek_S","gercek_cap_px"):
        x = [r[feature] for r in pairs]
        for kind in ("eski","yeni"):
            y = [r[f"{kind}_egitim_w"] for r in pairs]
            stats.append({"ozellik":feature,"agirlik":kind,"kesi_n":len(x),
                          "pearson_r":float(pearsonr(x,y).statistic),"spearman_rho":float(spearmanr(x,y).statistic)})
    write_csv(ROOT/"korelasyonlar.csv",stats,list(stats[0]))
    train = [r for r in weights if r["bolum"]=="train" and r["nesne_indeksi"] is not None]
    summary = {"planlar":list(SEEDS),"mapping_seed":manifest["mapping_seed"],
               "mapping_sha256":manifest["files"]["site_mapping.json"],
               "weights_sha256":manifest["files"]["weights.json"],"kesi_konumu":len(pairs),
               "egitim_pozitif":len(train),"egitim_negatif":sum(r["bolum"]=="train" and r["nesne_indeksi"] is None for r in weights),
               "ham_normalizasyon_paydasi":manifest["train_positive_mean"],
               "normalize_ortalama":fsum(r["egitim_w"] for r in train)/len(train),
               "normalize_min":min(r["egitim_w"] for r in train),"normalize_maks":max(r["egitim_w"] for r in train),
               "kendi_konumuna_atanan":0,"ayni_sayisal_agirlik":sum(r["eski_egitim_w"]==r["yeni_egitim_w"] for r in pairs),
               "ayni_kaynak_farkli_konum":sum(r["alici_kaynak"]==r["verici_kaynak"] for r in pairs),
               "gercek_S_korundu":True,"ham_ve_normalize_dagilim_birebir":True,
               "korelasyonlar":stats,"egitim_baslatildi":False,"resmi_test":False}
    write_json(ROOT/"hazirlik_ozeti.json",summary)
    fig,axes = plt.subplots(1,3,figsize=(13,4),layout="constrained")
    old = np.array([r["eski_egitim_w"] for r in pairs])
    new = np.array([r["yeni_egitim_w"] for r in pairs])
    bins = np.linspace(old.min(),old.max(),26)
    for vect,color,label,style in ((old,"#2c7589","Arşiv λ=8","-"),(new,"#a95031","Rastgele kontrol","--")):
        axes[0].hist(vect,bins=bins,histtype="step",color=color,label=label,linestyle=style,linewidth=1.6)
    axes[0].set(title="Birebir aynı ağırlık dağılımı",xlabel="Normalize ağırlık",ylabel="Kesi konumu")
    axes[0].legend(fontsize=8)
    for ax,feature,title in zip(axes[1:],("gercek_S","gercek_cap_px"),("Gerçek yapısal önem S","Gerçek damar çapı (px)"),strict=True):
        x = [r[feature] for r in pairs]
        ax.scatter(x,old,s=10,alpha=.28,color="#2c7589",label="Arşiv λ=8")
        ax.scatter(x,new,s=10,alpha=.26,color="#a95031",label="Rastgele kontrol")
        ax.set(title=title,xlabel=title,ylabel="Normalize ağırlık")
    fig.suptitle("Rastgele kontrol · 960 eğitim kesi konumu")
    fig.savefig(ROOT/"eslestirme_ve_dagilim.png",dpi=280)
    plt.close(fig)
    print(ROOT)


if __name__=="__main__":
    main()
