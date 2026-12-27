"""Mevcut bağımsız FIVES parçaları üzerinde dokuz yeni checkpoint'i değerlendirir."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from ultralytics import YOLO

from evaluate_diameter_repeats import MODELS, SEEDS, ready_runs
from evaluate_lambda_optimization import provenance
from evaluate_random_weight_control import CONTROL, DEST as CONTROL_VAL, control_runs
from final_detection import score_totals
from generate_gaps import write_json
from prepare_corrected_boxes import CorrectedCapture, OUTPUT as CORRECTED, archived_detection_check
from prepare_final_test import CONF, CUTOFF, DATA, PROJECT_ROOT, ROOT as ORIGINAL, WEIGHTS, config
from train_baseline_yolo26 import OUTPUT as BASELINE, load_json, loss_rows, sha256
from train_diameter_repeats import REPEATS as DIAMETER_REPEATS
from train_diameter_yolo import VARIANTS, training_path
from train_random_weight_control import inputs, locked_mapping
from train_structural_yolo import experiment_inputs


ROOT = CORRECTED.with_name("final_family_test")
FAMILIES = (*MODELS,CONTROL)
ALL_SEEDS = (42,*SEEDS)


def verify(files):
    for name,digest in files.items():
        if sha256(PROJECT_ROOT/name)!=digest:
            raise ValueError(f"Referans dosya değişmiş: {name}")


def protect():
    corrected = CORRECTED/"final_manifest.json"
    prior = load_json(corrected)
    evidence = load_json(CORRECTED/"protected_inputs_sha256.json")
    frozen = load_json(ORIGINAL/"frozen_protocol.json")
    assert config()==frozen and prior["aglar"]==frozen["models"]
    files = {**prior["ciktilar"],corrected.relative_to(PROJECT_ROOT).as_posix():sha256(corrected)}
    files.update({k:v for k,v in evidence.items() if k.startswith((
        "data/processed/yolo_gap_test/","runs/final_test/ap_","runs/final_test/detection_stage",
        "runs/final_test/leakage_audit","runs/final_test/frozen_protocol"))})
    cache = DATA/"labels/test.cache"
    files[cache.relative_to(PROJECT_ROOT).as_posix()] = sha256(cache)
    verify(files)
    return files


def new_runs():
    repeats,missing = ready_runs()
    assert len(repeats)==4 and not missing
    values = inputs()
    manifest,weights = locked_mapping(values)
    control,missing_control = control_runs(values,manifest,weights)
    assert len(control)==3 and not missing_control
    recorded = load_json(DIAMETER_REPEATS/"evaluation/sonuclar.json")["yeni_cap_checkpoint_denetimleri"]
    recorded_control = load_json(CONTROL_VAL/"sonuclar.json")["checkpoint_denetimleri"]
    reproduction,settings = experiment_inputs()
    history = loss_rows(BASELINE/"main")
    runs = {}
    selected = [*((m,42,training_path(m)) for m in VARIANTS),*repeats,*((CONTROL,s,p) for s,p in control)]
    for model,seed,run in selected:
        reference_args = values[1] if model==CONTROL else settings
        _,audit = provenance(run,reference_args,history,reproduction["initial_sha256"],seed=seed,allow_resume=True)
        key = f"seed_{seed}"
        prior = recorded_control[key] if model==CONTROL else recorded[f"{model}/{key}"]
        assert audit==prior
        runs[model,seed] = (run/"weights/best.pt",audit)
    assert len(runs)==9
    return runs


def old_results(rows):
    detection,parts,_ = load_json(ORIGINAL/"detection_stage.json")
    corrected = load_json(CORRECTED/"final_test_report.json")
    evidence = load_json(CORRECTED/"detection_integrity.json")
    assert detection==corrected["tespit"] and evidence["seed42_tp_fp_fn_ve_ap_dizileri_ayni"]
    assert len(detection)==6 and len(parts)==6*len(rows)
    frozen = load_json(ORIGINAL/"frozen_protocol.json")
    for key,path in WEIGHTS.items():
        assert sha256(path)==frozen["models"][f"{key[0]}/{key[1]}"]["sha256"]
    archived_detection_check(detection,parts)
    metadata = {r["goruntu"]:r for r in rows}
    for p in parts:
        r = metadata[p["goruntu"]]
        assert (p["kaynak"],p["kume"],p["gt"],p["S"])==(r["kaynak"],r["bootstrap_kume"],
                                                       int(r["kutu_xyxy"] is not None),r.get("S"))
        assert p["ortak_w"]==(1+2*r["S"] if p["gt"] else 0)
    return detection,parts


def geometric_match(boxes,truth):
    if not boxes or truth is None:
        return 0
    a = np.asarray([b[:4] for b in boxes])
    b = np.asarray(truth)
    intersection = np.maximum(0,np.minimum(a[:,2:],b[2:])-np.maximum(a[:,:2],b[:2])).prod(axis=1)
    union = np.prod(a[:,2:]-a[:,:2],axis=1)+np.prod(b[2:]-b[:2])-intersection
    return int(np.any(intersection/union>=.50))


def evaluate_new(rows,model,seed,checkpoint,audit):
    tag = f"{model}_{seed}"
    stage = ROOT/"captures"
    record_path,ap_path = stage/f"{tag}.json",stage/f"{tag}.npz"
    if record_path.exists():
        result = load_json(record_path)
        assert result["checkpoint_sha256"]==audit["best_sha256"] and result["ap_sha256"]==sha256(ap_path)
        print(f"Arşivli çıkarım doğrulandı · {tag}",flush=True)
        return result
    holders = []

    def factory(*args,**kwargs):
        x = CorrectedCapture(*args,**kwargs)
        holders.append(x)
        return x

    with TemporaryDirectory(prefix="retina-family-test-",ignore_cleanup_errors=True) as scratch:
        def memory_cache(prefix,path,data,version):
            data["version"] = version

        with patch("ultralytics.data.dataset.save_dataset_cache_file",side_effect=memory_cache):
            metrics = YOLO(str(checkpoint)).val(validator=factory,data=str(DATA/"data.yaml"),split="test",
                imgsz=512,device=0,batch=8,workers=2,conf=.001,plots=False,project=scratch,name=tag)
    capture = holders[0]
    meta = {r["goruntu"]:r for r in rows}
    assert capture.items.keys()==meta.keys()
    clusters = sorted({r["bootstrap_kume"] for r in rows})
    indices = {name:i for i,name in enumerate(clusters)}
    confidence,ap,src,parts,modes,differences = [],[],[],[],set(),[]
    for key,(scores,native,tp,n,_,gt) in capture.items.items():
        row = meta[key]
        assert gt==int(row["kutu_xyxy"] is not None)
        tile,geometry,tensor = capture.original_tiles[key]
        assert len(tile)==n and geometry.tile_hw==(512,512)
        modes.add((tensor,geometry.ratio_yx,geometry.pad_xy))
        if geometric_match(tile,row["kutu_xyxy"])!=tp:
            differences.append(key)
        confidence.extend(scores.tolist())
        ap.extend(native.tolist())
        src.extend([indices[row["bootstrap_kume"]]]*len(scores))
        parts.append({"model":model,"seed":seed,"goruntu":key,"kaynak":row["kaynak"],"kume":row["bootstrap_kume"],
                      "gt":gt,"tp":tp,"fp":n-tp,"S":row.get("S"),"cap_piksel":row.get("cap_piksel"),
                      "tur":row.get("tur","negatif"),"boyut":row.get("boyut"),
                      "ortak_w":1+2*row["S"] if gt else 0,"yuksek":bool(gt and row["S"]>=CUTOFF),
                      "parca_kutulari":tile})
    order = np.argsort(-np.asarray(confidence),kind="stable")
    np.savez_compressed(ap_path,tp=np.asarray(ap,dtype=bool).reshape(-1,10)[order],
                        clusters=np.asarray(src,dtype=np.int32)[order],confidence=np.asarray(confidence)[order])
    result = {"checkpoint_sha256":audit["best_sha256"],"ap_sha256":sha256(ap_path),"parts":parts,
              "geometry":{"modes":sorted(modes),"native_transform_parity":True,"tile_match_differences":differences},
              "metrics":{"model":model,"seed":seed,"n":len(parts),"gt":sum(r["gt"] for r in parts),
                         "map50":float(metrics.box.map50),"map50_95":float(metrics.box.map),**score_totals(parts)}}
    write_json(record_path,result)
    print(f"Tamamlandı · {tag} · 1.400 parça",flush=True)
    return result


def main():
    (ROOT/"captures").mkdir(parents=True,exist_ok=True)
    files = protect()
    rows = load_json(DATA/"annotations.json")
    assert len(rows)==1400 and len({r["kaynak"] for r in rows})==200 and sum(r["kutu_xyxy"] is not None for r in rows)==1200
    assert all(r["bolum"]=="test" for r in rows)
    detection,parts = old_results(rows)
    print("Altı doğrulanmış test kaydı yeniden kullanılacak · dokuz yeni checkpoint",flush=True)
    runs = new_runs()
    for checkpoint,audit in runs.values():
        files[checkpoint.relative_to(PROJECT_ROOT).as_posix()] = audit["best_sha256"]
    verify(files)
    protocol = {"split":"test","girdi_sha256":files,"checkpoint_denetimi":{f"{m}/{s}":v[1] for (m,s),v in runs.items()},
                "mevcut_test_incelemesi":True,"yeni_test_verisi":False,"guven":CONF,"iou":.50,"ortak_agirlik":"1 + 2S"}
    lock = ROOT/"protokol.json"
    if lock.exists():
        assert load_json(lock)==protocol
    else:
        write_json(lock,protocol)
    geometry = {}
    for (model,seed),(path,audit) in runs.items():
        result = evaluate_new(rows,model,seed,path,audit)
        detection.append(result["metrics"])
        parts.extend(result["parts"])
        geometry[f"{model}/{seed}"] = result["geometry"]
    verify(files)
    assert len(detection)==15 and len(parts)==21000
    write_json(ROOT/"captured.json",{"metrics":detection,"parts":parts,"geometry":geometry,
               "reused":6,"evaluated":9,"previous_repair_unchanged":True})


if __name__=="__main__":
    main()
