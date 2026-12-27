"""Dondurulmuş bağımsız test protokolünü çalıştırır ve girdileri yeniden doğrular."""

from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from ultralytics.utils.metrics import compute_ap

from final_detection import evaluate
from final_repair import evaluate_repair, repair_summary
from final_statistics import bootstrap, repeat_summary, weighted_ap
from final_test_report import documents, outputs, plots
from generate_gaps import write_json
from prepare_final_test import DATA, PROJECT_ROOT, ROOT, config
from prepare_yolo_gap_pilot import sha256
from train_baseline_yolo26 import load_json


def rel(path):
    return path.relative_to(PROJECT_ROOT).as_posix()


def snapshot(paths):
    return {rel(path):sha256(path) for path in sorted(paths) if path.is_file()}


def verify(entries):
    for name,digest in entries.items():
        if sha256(PROJECT_ROOT/name)!=digest:
            raise RuntimeError(f"Girdi değişti · {name}")


def preflight():
    lock = ROOT/"execution_sha256.json"
    if lock.exists():
        execution = load_json(lock)
        verify(execution["files"])
        return execution
    sources = list((PROJECT_ROOT/"src").rglob("*.py"))
    assert len(sources)>5
    data = list(DATA.rglob("*"))
    execution = {"files":snapshot([*sources,*data,ROOT/"frozen_protocol.json",ROOT/"leakage_audit.json"]),
                 "versions":{p:version(p) for p in ("ultralytics","torch","numpy","scikit-image","opencv-python","matplotlib","Pillow")},
                 "gpu":torch.cuda.get_device_name(0)}
    write_json(lock,execution)
    return execution


def validate_ap():
    # Tekrarlanan kaynakların açıkça çoğaltılmış tahminleriyle aynı AP.
    clusters = np.array([0,1,0,2,1,2,1])
    tp = np.array([[0,0],[1,1],[1,0],[0,0],[1,0],[1,1],[0,0]],dtype=bool)
    # IoU ekseninde ikinci sütunun kopyaları ortalamayı doğrudan sınar.
    for counts in (np.array([1,1,1]),np.array([0,2,1]),np.array([4,1,0])):
        repeated = np.repeat(tp,counts[clusters],axis=0)
        gt = 2*counts.sum()
        rank = np.arange(1,len(repeated)+1)
        expected = [compute_ap(column.cumsum()/gt,column.cumsum()/rank)[0] for column in repeated.T]
        geometry = [np.flatnonzero(column) for column in tp.T]
        assert np.allclose(weighted_ap(counts,clusters,geometry,gt),(expected[0],np.mean(expected)))


def main():
    start = perf_counter()
    protocol = load_json(ROOT/"frozen_protocol.json")
    assert config()==protocol
    validate_ap()
    execution = preflight()
    rows = load_json(DATA/"annotations.json")
    ds = load_json(DATA/"dataset_report.json")
    leak = load_json(ROOT/"leakage_audit.json")
    assert len(rows)==ds["records"] and len({r["kaynak"] for r in rows})==ds["used_sources"]
    print(f"Kod ve test girdileri sabitlendi · {len(execution['files'])} dosya",flush=True)

    staging = ROOT/"detection_stage.json"
    if staging.exists():
        detection,detected,subgroups = load_json(staging)
    else:
        detection,detected,subgroups = evaluate(rows)
        write_json(staging,(detection,detected,subgroups))
    boxes = load_json(ROOT/"seed42_boxes.json")
    if (ROOT/"repair_cases.json").exists() and (ROOT/"repair_decisions.json").exists():
        cases,audits = (load_json(ROOT/name) for name in ("repair_cases.json","repair_decisions.json"))
    else:
        cases,audits = evaluate_repair(rows,boxes,protocol)
    assert len(detected)==6*len(rows) and len(cases)==len(audits)==4*len(rows)
    repair = repair_summary(cases,audits)
    repeats = repeat_summary(detection)
    boot_file = ROOT/"bootstrap_stage.json"
    if boot_file.exists():
        intervals = load_json(boot_file)
    else:
        intervals = bootstrap(detection,detected,cases)
        write_json(boot_file,intervals)
    subgroups = outputs(rows,detection,repeats,repair,detected,cases,subgroups,intervals)
    plots(repeats,repair,rows,cases,boxes,protocol)
    previous = load_json(ROOT/"input_sha256.json")
    verify(previous)
    verify(execution["files"])
    assert config()==protocol
    integrity = {"degisen_girdi":0,"onceki_dosyalar":len(previous),"dondurulmus_dosyalar":len(execution["files"]),
                 "model_sha256_dogrulandi":True}
    report = {"protokol":protocol,"veri":ds,"sizinti":leak,"tespit":detection,"tekrar":repeats,"onarim":repair,
              "alt_grup":subgroups,"bootstrap":intervals,"dosya_butunlugu":integrity,
              "ortam":{k:v for k,v in execution.items() if k!="files"},"bu_calisma_suresi_s":perf_counter()-start}
    documents(report)
    write_json(ROOT/"final_test_report.json",report)
    write_json(ROOT/"final_manifest.json",{
        "protokol":rel(ROOT/"frozen_protocol.json"),"test_verisi":rel(DATA),"doi":protocol["official_dataset"],
        "aglar":protocol["models"],"butunluk":integrity,"girdi_sha256":rel(ROOT/"input_sha256.json"),
        "calisma_sha256":rel(ROOT/"execution_sha256.json"),
        "kodlar":[path for path in execution["files"] if path.startswith("src/")],
        "ciktilar":snapshot(path for path in ROOT.rglob("*") if path.name!="final_manifest.json"),
    })
    print("Bağımsız test tamamlandı · önceki dosyalar ve dondurulmuş girdiler SHA-256 ile doğrulandı",flush=True)


if __name__=="__main__":
    main()
