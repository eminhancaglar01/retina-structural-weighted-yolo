"""Resmî test maskelerinde dondurulmuş iki onarım sürümünü karşılaştırır."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image

from analyze_topology import analyze_mask
from inspect_dataset import mask_plane, read_png
from prepare_final_test import DATA, MODELS, RAW, ROOT
from repair_vessels import Parameters as V1, repair_vessels as repair_v1
from repair_vessels_v2 import Parameters as V2, repair_vessels as repair_v2
from run_repair_optimization import connectivity_context, losses, outcome
from run_vessel_repair import measures, summarize
from generate_gaps import write_json


def image_source(name):
    with Image.open(RAW/"test/Original"/name) as image:
        photo = np.asarray(image.convert("RGB"))
    ref = mask_plane(read_png(RAW/"test/Ground truth"/name)[0]) > 0
    return photo, ref


def damaged_mask(row, ref):
    x, y = row["parca_sol_ust_xy"]
    damaged = ref.copy()
    with Image.open(DATA/row["goruntu"]) as image:
        damaged[y:y+512,x:x+512] = np.asarray(image)[...,2]>0
    assert not np.any(damaged & ~ref)
    assert int((ref & ~damaged).sum()) == row.get("silinen_piksel",0)
    return damaged


def repair_source(job):
    rows, boxes, protocol = job
    cv2.setNumThreads(1)
    photo, ref = image_source(rows[0]["kaynak"])
    topology = analyze_mask(ref)
    labels = cv2.connectedComponents(ref.astype(np.uint8),connectivity=8)[1]
    output, audits = [], []
    parameters = ((repair_v1,V1(**protocol["v1"]),"v1"), (repair_v2,V2(**protocol["v2"]),"v2"))
    for row in rows:
        damaged = damaged_mask(row,ref)
        positive = row["kutu_xyxy"] is not None
        before = analyze_mask(damaged) if positive else topology
        stats = measures(damaged,before,ref,topology)
        context = connectivity_context(damaged,labels,topology[0],row.get("merkez_xy"))
        initial = losses(damaged,context)
        for model in MODELS:
            for repair,param,version in parameters:
                key = row["goruntu"]
                fixed, decisions = repair(photo,damaged,boxes[model][key],param)
                changed = any(d["kabul"] for d in decisions)
                end = losses(fixed,context) if changed else initial
                after = measures(fixed,analyze_mask(fixed),ref,topology) if changed else stats
                index = {"goruntu":key,"model":model,"surum":version}
                result = outcome(row,damaged,fixed,decisions,ref,labels,initial,end)
                output.append({**index,"seed":42,"kaynak":row["kaynak"],"kume":row["bootstrap_kume"],
                               "tur":row.get("tur","negatif"),"boyut":row.get("boyut"),"cap_piksel":row.get("cap_piksel"),
                               "S":row.get("S"),"gt":int(positive),**result,
                               **{f"{prefix}_{metric}":value for prefix,metrics in (("once",stats),("sonra",after))
                                  for metric,value in metrics.items()},
                               **{f"{prefix}_kayip_{scale}":value for prefix,metrics in (("once",initial),("sonra",end))
                                  for scale,value in metrics.items()}})
                audits.append({**index,"kararlar":decisions})
    return output,audits


def evaluate_repair(rows,predictions,protocol):
    sources = {}
    for row in rows:
        sources.setdefault(row["kaynak"],[]).append(row)
    jobs = [(group,{model:{r["goruntu"]:predictions[model][r["goruntu"]] for r in group}
                    for model in MODELS},protocol) for group in sources.values()]
    records,audits = [],[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for index,(cases,decisions) in enumerate(pool.map(repair_source,jobs),1):
            records.extend(cases)
            audits.extend(decisions)
            if index%25==0:
                print(f"Onarım · {index}/{len(jobs)} test kaynağı",flush=True)
    assert len(records)==len(rows)*4
    write_json(ROOT/"repair_decisions.json",audits)
    write_json(ROOT/"repair_cases.json",records)
    return records,audits


def repair_summary(records,audits):
    table = []
    for model in MODELS:
        for version in ("v1","v2"):
            cases = [r for r in records if (r["model"],r["surum"])==(model,version)]
            details = [r for r in audits if (r["model"],r["surum"])==(model,version)]
            out = summarize(cases,details)
            out["sonuclar"] = {status:out["sonuclar"].get(status,0) for status in (
                "basarili","basarisiz","reddedildi","tespit_yok","gereksiz_onarim","negatif_korundu")}
            sums = out["toplamlar"]
            added = sums["yanlis_piksel"]+sums["geri_kazanilan"]
            out["kabul_yollari"] = dict(Counter(d["secilen"].get("yol","dogru")
                                                 for a in details for d in a["kararlar"] if d["kabul"]))
            table.append({"model":model,"surum":version,"seed":42,"basari_orani":out["sonuclar"]["basarili"]/out["pozitif"],
                          "yanlis_ekleme_orani":sums["yanlis_piksel"]/added if added else None,**out})
    return table
