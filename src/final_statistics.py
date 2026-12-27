"""Seed değişkenliği ve kaynak kümeli eşleştirilmiş test bootstrap'ı."""

from collections import defaultdict
from statistics import mean, stdev

import numpy as np

from final_detection import METRICS
from prepare_final_test import BOOT_REPS, BOOT_SEED, MODELS, ROOT, SEEDS


def repeat_summary(detection):
    index = {(r["model"],r["seed"]):r for r in detection}
    table = []
    for metric in METRICS:
        a,b = ([index[model,seed][metric] for seed in SEEDS] for model in MODELS)
        delta = [y-x for x,y in zip(a,b,strict=True)]
        for label, values in (*zip(MODELS,(a,b),strict=True),("lambda_8 - standart",delta)):
            table.append({"metrik":metric,"grup":label,**{f"seed_{seed}":v for seed,v in zip(SEEDS,values,strict=True)},
                          "ortalama":mean(values),"ornek_ss":stdev(values)})
    return table


def ratio(num,den):
    return np.divide(num,den,out=np.full_like(num,np.nan,dtype=float),where=den>0)


def weighted_ap(counts, clusters, native, ground_truth):
    """Standart 101 noktalı AP'yi kaynak tekrarlarını ağırlıklandırarak hesaplar."""
    weights = counts[clusters]
    predicted = np.cumsum(weights)
    grid = np.linspace(0,1,101)
    result = []
    for indices in native:
        active = indices[weights[indices]>0]
        true = np.cumsum(weights[active])
        precision = true/predicted[active]
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        ranks = np.searchsorted(true/ground_truth,grid)
        result.append(np.r_[envelope,0.][ranks].mean())
    return result[0],np.mean(result)


def bootstrap(detection, detected_parts, repaired_parts):
    groups = sorted({r["kume"] for r in detected_parts})
    index = {group:i for i,group in enumerate(groups)}
    n = len(groups)
    draws = np.random.default_rng(BOOT_SEED).multinomial(n,np.full(n,1/n),size=BOOT_REPS)
    output = []

    def interval(phase,comparison,metric,values,point):
        finite = values[np.isfinite(values)]
        lo,hi = np.quantile(finite,[.025,.975]) if len(finite) else (None,None)
        output.append({"asama":phase,"karsilastirma":comparison,"metrik":metric,"fark":float(point),
                       "ga95_alt":lo,"ga95_ust":hi,"tekrar":BOOT_REPS,"tanimli_tekrar":len(finite),"kume":n})

    by_run = defaultdict(list)
    for row in detected_parts:
        by_run[row["model"],row["seed"]].append(row)
    fixed = {(r["model"],r["seed"]):r for r in detection}
    series = {}
    for (model,seed), cases in by_run.items():
        sums = np.zeros((n,7))
        for r in cases:
            sums[index[r["kume"]]] += [r["tp"],r["fp"],r["gt"],r["ortak_w"]*r["tp"],
                                        r["ortak_w"],r["yuksek"]*r["tp"],r["yuksek"]]
        tp,fp,gt,wt,w,ht,h = (draws @ sums).T
        values = {"precision":ratio(tp,tp+fp),"recall":ratio(tp,gt),"f1":ratio(2*tp,tp+fp+gt),
                  "weighted_recall":ratio(wt,w),"high_recall":ratio(ht,h)}
        with np.load(ROOT/f"ap_{model}_{seed}.npz") as ap:
            src = ap["clusters"]
            positions = [np.flatnonzero(column) for column in ap["tp"].T]
        measured = weighted_ap(np.ones(n,dtype=int),src,positions,sums[:,2].sum())
        reference = [fixed[model,seed][key] for key in ("map50","map50_95")]
        assert np.allclose(measured,reference,rtol=0,atol=1e-12),(model,seed,measured,reference)
        aps = np.asarray([weighted_ap(count,src,positions,total) for count,total in zip(draws,gt,strict=True)])
        values["map50"],values["map50_95"] = aps.T
        series[model,seed] = values
        print(f"Bootstrap tespit · {model} seed {seed} · {BOOT_REPS} tekrar",flush=True)

    for metric in METRICS:
        differences, points = [], []
        for seed in SEEDS:
            delta = series["lambda_8",seed][metric]-series["standart",seed][metric]
            point = fixed["lambda_8",seed][metric]-fixed["standart",seed][metric]
            interval("tespit",f"λ=8 − standart / seed {seed}",metric,delta,point)
            differences.append(delta)
            points.append(point)
        interval("tespit","λ=8 − standart / üç seed ortalaması",metric,np.mean(differences,axis=0),mean(points))

    repair = defaultdict(list)
    for row in repaired_parts:
        repair[row["model"],row["surum"]].append(row)
    keys = ("basari_orani","dogru_ekleme_orani","yanlis_baglanti_orani","negatif_onarim_orani",
            "sonra_dice","sonra_cldice",*(f"sonra_kayip_{scale}" for scale in ("global","64","128","256")))
    estimates = {}
    for key,cases in repair.items():
        accum = np.zeros((n,len(keys),2))
        for r in cases:
            positive = r["gt"]
            metrics = [(r["sonuc"]=="basarili",positive),(r["geri_kazanilan"],r["geri_kazanilan"]+r["yanlis_piksel"]),
                       (r["yanlis_baglanti"],r["kabul"]),(r["sonuc"]=="gereksiz_onarim",1-positive)]
            metrics.extend((r[k] if positive and r[k] is not None else 0,int(positive and r[k] is not None))
                           for k in keys[4:])
            accum[index[r["kume"]]] += metrics
        expected = accum.sum(axis=0)
        estimates[key] = [(ratio(draws@a[:,0],draws@a[:,1]),float(ratio(p[0],p[1])))
                          for a,p in zip(accum.transpose(1,0,2),expected,strict=True)]
    comparisons = (("standart V2 − V1",("standart","v2"),("standart","v1")),
                   ("λ=8 V2 − V1",("lambda_8","v2"),("lambda_8","v1")),
                   ("λ=8 V2 − standart V1",("lambda_8","v2"),("standart","v1")),
                   ("λ=8 V2 − standart V2",("lambda_8","v2"),("standart","v2")))
    for label,right,left in comparisons:
        for metric,(x,p),(y,q) in zip(keys,estimates[right],estimates[left],strict=True):
            interval("onarim",label,metric,x-y,p-q)
    return output
