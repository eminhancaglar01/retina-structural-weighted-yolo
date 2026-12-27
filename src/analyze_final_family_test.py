"""Sabit checkpoint'ler için ortak test ölçütleri ve eşleştirilmiş kaynak bootstrap'ı."""

from collections import defaultdict
from itertools import combinations
from statistics import mean, stdev

import numpy as np

from capture_final_family_test import ALL_SEEDS, FAMILIES, ORIGINAL, ROOT, verify
from final_statistics import ratio, weighted_ap
from generate_gaps import write_csv, write_json
from prepare_final_test import BOOT_REPS, BOOT_SEED, CUTOFF
from train_baseline_yolo26 import load_json


GROUPS = {"thin_recall":"7–<12 px","mid_recall":"12–<19 px","thick_recall":"19–28 px",
          "high_recall":"Yüksek önem","low_recall":"Düşük önem",
          "branch_recall":"Dallanma yakını","normal_recall":"Normal damar"}
METRICS = ("map50","map50_95","precision","recall","f1","weighted_recall","tp","fp","fn",*GROUPS)


def group_membership(row):
    if not row["gt"]:
        return ()
    diameter = row["cap_piksel"]
    assert 7<=diameter<=28
    return ("thin_recall" if diameter<12 else "mid_recall" if diameter<19 else "thick_recall",
            "high_recall" if row["S"]>=CUTOFF else "low_recall",
            {"normal":"normal_recall","dallanma_yakini":"branch_recall"}[row["tur"]])


def columns(cases,indices):
    out = np.zeros((len(indices),5+2*len(GROUPS)))
    offset = {g:5+2*i for i,g in enumerate(GROUPS)}
    for r in cases:
        row = out[indices[r["kume"]]]
        row[:5] += (r["tp"],r["fp"],r["gt"],r["ortak_w"]*r["tp"],r["ortak_w"])
        for g in group_membership(r):
            col = offset[g]
            row[col:col+2] += (r["tp"],1)
    return out


def rates(totals):
    tp,fp,gt,wt,w,*groups = totals.T
    fields = {"tp":tp,"fp":fp,"fn":gt-tp,"precision":ratio(tp,tp+fp),"recall":ratio(tp,gt),
              "f1":ratio(2*tp,tp+fp+gt),"weighted_recall":ratio(wt,w)}
    fields.update({name:ratio(groups[2*i],groups[2*i+1]) for i,name in enumerate(GROUPS)})
    return fields


def subgroup_summary(runs,parts):
    by_run = defaultdict(list)
    for part in parts:
        by_run[part["model"],part["seed"]].append(part)
    index = {(r["model"],r["seed"]):r for r in runs}
    assert index.keys()=={(m,s) for m in FAMILIES for s in ALL_SEEDS}
    subgroups,matrices = [],{}
    cluster_names = sorted({r["kume"] for r in parts})
    indices = {g:i for i,g in enumerate(cluster_names)}
    assert len(indices)==199
    for key,row in index.items():
        cases = by_run[key]
        assert len(cases)==1400 and len({r["goruntu"] for r in cases})==1400
        matrix = columns(cases,indices)
        matrices[key] = matrix
        total = matrix.sum(axis=0)
        for metric,value in rates(total[None,:]).items():
            if metric in row:
                assert np.isclose(row[metric],value[0],rtol=0,atol=1e-12)
            row[metric] = int(value[0]) if metric in ("tp","fp","fn") else float(value[0])
        for i,(group,label) in enumerate(GROUPS.items()):
            hit,n = map(int,total[5+2*i:7+2*i])
            subgroups.append({"model":key[0],"seed":key[1],"olcut":group,"grup":label,"n":n,
                              "tp":hit,"fn":n-hit,"recall":hit/n})
    assert all(sum(m[:,2])==1200 for m in matrices.values())
    return index,matrices,subgroups


def metric_scale(metric):
    return 1 if metric in ("tp","fp","fn") else 100


def sampling(index,matrices):
    n = next(iter(matrices.values())).shape[0]
    draws = np.random.default_rng(BOOT_SEED).multinomial(n,np.full(n,1/n),size=BOOT_REPS)
    result = {}
    for (model,seed),matrix in matrices.items():
        totals = draws@matrix
        values = rates(totals)
        path = (ORIGINAL/f"ap_{model}_{seed}.npz" if model in FAMILIES[:2]
                else ROOT/"captures"/f"{model}_{seed}.npz")
        with np.load(path) as p:
            clusters = p["clusters"]
            positions = [np.flatnonzero(column) for column in p["tp"].T]
        raw = weighted_ap(np.ones(n,dtype=int),clusters,positions,matrix[:,2].sum())
        expected = [index[model,seed][key] for key in ("map50","map50_95")]
        assert np.allclose(raw,expected,rtol=0,atol=1e-12)
        ap = np.array([weighted_ap(draw,clusters,positions,total) for draw,total in zip(draws,totals[:,2],strict=True)])
        values["map50"],values["map50_95"] = ap.T
        result[model,seed] = values
        print(f"Bootstrap · {model} seed {seed} · {BOOT_REPS} tekrar",flush=True)
    return result


def summary(index,samples):
    families,deltas,intervals = [],[],[]
    for metric in METRICS:
        scale = metric_scale(metric)
        unit = "kutu" if scale==1 else "yüzde puan"
        for model in FAMILIES:
            numbers = [index[model,s][metric] for s in ALL_SEEDS]
            families.append({"model":model,"olcut":metric,"ortalama":mean(numbers),"ornek_ss":stdev(numbers),"n":3})
        for left,right in combinations(FAMILIES,2):
            differences = [scale*(index[right,s][metric]-index[left,s][metric]) for s in ALL_SEEDS]
            deltas.append({"referans":left,"model":right,"olcut":metric,"birim":unit,
                           **{f"seed_{s}":v for s,v in zip(ALL_SEEDS,differences,strict=True)},
                           "ortalama":mean(differences),"ornek_ss":stdev(differences)})
            draws = [scale*(samples[right,s][metric]-samples[left,s][metric]) for s in ALL_SEEDS]
            for seed,value,point in zip((*ALL_SEEDS,"ortalama"),(*draws,np.mean(draws,axis=0)),
                                        (*differences,mean(differences)),strict=True):
                finite = value[np.isfinite(value)]
                lo,hi = np.quantile(finite,[.025,.975])
                intervals.append({"referans":left,"model":right,"olcut":metric,"seed":seed,"birim":unit,
                                  "fark":point,"ga95_alt":float(lo),"ga95_ust":float(hi),
                                  "kume":199,"tekrar":BOOT_REPS,"tanimli":len(finite)})
    return families,deltas,intervals


def previous_interval_check(intervals):
    reference = load_json(ORIGINAL.with_name("final_test_corrected")/"final_test_report.json")["bootstrap"]
    wanted = [r for r in reference if r["asama"]=="tespit"]
    num = 0
    for expected in wanted:
        metric = expected["metrik"]
        scope = expected["karsilastirma"]
        seed = int(scope[-2:]) if scope[-2:].isdigit() else "ortalama"
        ours = next(r for r in intervals if (r["referans"],r["model"],r["olcut"],r["seed"])==("standart","lambda_8",metric,seed))
        assert np.allclose([ours[k] for k in ("fark","ga95_alt","ga95_ust")],
                           [100*expected[k] for k in ("fark","ga95_alt","ga95_ust")],rtol=0,atol=1e-10)
        num += 1
    assert num==28
    return num


def main():
    protocol = load_json(ROOT/"protokol.json")
    verify(protocol["girdi_sha256"])
    captured = load_json(ROOT/"captured.json")
    detection,parts = captured["metrics"],captured["parts"]
    index,matrices,subgroups = subgroup_and_prepare(detection,parts)
    samples = sampling(index,matrices)
    families,deltas,intervals = summary(index,samples)
    continuity = previous_interval_check(intervals)
    flat_parts = [{k:v for k,v in r.items() if k!="parca_kutulari"} for r in parts]
    for name,items in (("seed_sonuclari.csv",detection),("aile_ozetleri.csv",families),("alt_gruplar.csv",subgroups),
                       ("eslesmis_farklar.csv",deltas),("bootstrap_ga.csv",intervals),("parca_sonuclari.csv",flat_parts)):
        write_csv(ROOT/name,items,list(dict.fromkeys(k for r in items for k in r)))
    verify(protocol["girdi_sha256"])
    write_json(ROOT/"sonuclar.json",{"split":"test","parca":1400,"pozitif":1200,"kaynak":200,"bootstrap_kume":199,
               "seedler":ALL_SEEDS,"bootstrap_seed":BOOT_SEED,"bootstrap_tekrar":BOOT_REPS,"guven":.25,"iou":.50,
               "oncelikli_olcut":["map50_95","thin_recall"],"yeniden_kullanilan":captured["reused"],
               "yeni_degerlendirilen":captured["evaluated"],"seed_sonuclari":detection,"aile_ozetleri":families,
               "alt_gruplar":subgroups,"eslesmis":deltas,"bootstrap":intervals,"koordinat_denetimi":captured["geometry"],
               "onceki_ga_eslesmesi":continuity,"korunan_girdiler":len(protocol["girdi_sha256"]),
               "onceki_onarim_korundu":True,"test_daha_once_kullanildi":True})
    print(f"Tamamlandı · 15 checkpoint · {len(intervals)} eşleştirilmiş güven aralığı",flush=True)


def subgroup_and_prepare(detection,parts):
    assert len(detection)==15 and len(parts)==21000
    return subgroup_summary(detection,parts)


if __name__=="__main__":
    main()
