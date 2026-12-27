"""Ortak doğrulamada eşik taraması için güven ve eşleşme kayıtlarını üretir."""

from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
from ultralytics import YOLO

from evaluate_baseline_yolo26 import FIXED_CONF, IOU, MIN_CONF, ThresholdValidator, threshold_metrics
from evaluate_lambda_optimization import MODEL_RUNS, OUTPUT as LAMBDA_RUN
from generate_gaps import write_json
from train_baseline_yolo26 import DATA, load_json, sha256


ROOT = LAMBDA_RUN.parent/"confidence_analysis"
REPEATS = LAMBDA_RUN.parent/"repeat_experiments"
MODELS = {"standart":"Standart","lambda_8":"λ=8"}
SEEDS = (42,43,44)


class ConfidenceValidator(ThresholdValidator):
    """Önceki eşleştirmeyi kullanır ve her adayın ait olduğu parçayı saklar."""

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.expected = {}
        self.by_image = {}

    def _process_batch(self,preds,batch):
        key = Path(batch["im_file"]).resolve().relative_to(DATA.resolve()).as_posix()
        assert key in self.expected and key not in self.by_image
        assert len(batch["cls"]) == int(self.expected[key])
        begin = len(self.threshold_rows)
        result = super()._process_batch(preds,batch)
        self.by_image[key] = self.threshold_rows[begin:]
        return result


def setup():
    old = load_json(REPEATS/"evaluation/report.json")
    opt = load_json(LAMBDA_RUN/"sonuclar.json")
    assert old["iou"]==IOU and old["confidence"]==FIXED_CONF
    annotation = DATA/"annotations.json"
    split = DATA/"source_split.json"
    assert sha256(annotation)==opt["data_annotation_sha256"]
    assert sha256(split)==opt["data_split_sha256"]
    rows = sorted((r for r in load_json(annotation) if r["bolum"]=="val"),key=lambda r:r["goruntu"])
    assert len(rows)==826 and len({r["goruntu"] for r in rows})==826
    assert len({r["kaynak"] for r in rows})==118
    assert sum(r["kutu_xyxy"] is not None for r in rows)==708
    assert all(r["goruntu"].startswith("images/val/") and r["etiket"].startswith("labels/val/") for r in rows)
    checkpoints = {}
    for model,label in MODELS.items():
        for seed in SEEDS:
            if seed==42:
                run, audit = MODEL_RUNS[label][0], opt["audit"][label]
            else:
                run, audit = REPEATS/model/f"seed_{seed}",old["training_audit"][f"{model}/seed_{seed}"]
            file = run/"weights/best.pt"
            assert sha256(file)==audit["best_sha256"]
            checkpoints[model,seed] = file
    return rows,checkpoints,old


def protect(rows,checkpoints):
    files = [DATA/x for x in ("data.yaml","annotations.json","source_split.json","labels/val.cache")]
    files += [DATA/r[k] for r in rows for k in ("goruntu","etiket")]
    files += list(checkpoints.values())
    files += [REPEATS/"evaluation/report.json",LAMBDA_RUN/"sonuclar.json",REPEATS.parent/"final_test_corrected/final_manifest.json"]
    return {str(p):sha256(p) for p in files}


def evaluate_one(model,seed,checkpoint,rows):
    holders = []
    expected = {r["goruntu"]:r["kutu_xyxy"] is not None for r in rows}

    def factory(*args,**kwargs):
        validator = ConfidenceValidator(*args,**kwargs)
        validator.expected = expected
        holders.append(validator)
        return validator

    # Mevcut doğrulama önbelleğini kullan. Eski veri yoluna yazma.
    with patch("ultralytics.data.dataset.save_dataset_cache_file",side_effect=RuntimeError("Doğrulama önbelleği yazılamaz.")):
        native = YOLO(str(checkpoint)).val(validator=factory,data=str(DATA/"data.yaml"),split="val",
            device=0,imgsz=512,batch=8,workers=2,conf=MIN_CONF,plots=False,exist_ok=True,
            project=str(ROOT/"validation"),name=f"{model}_{seed}")
    captured = holders[0]
    assert captured.by_image.keys()==expected.keys() and captured.seen==826 and captured.ground_truths==708
    ids, scores, matched = [],[],[]
    for i,r in enumerate(rows):
        candidates = captured.by_image[r["goruntu"]]
        ids.extend([i]*len(candidates))
        scores.extend(score for score,_ in candidates)
        matched.extend(flag for _,flag in candidates)
    scores,matched = np.asarray(scores),np.asarray(matched,dtype=bool)
    baseline = threshold_metrics(scores,matched,708,FIXED_CONF)
    weight = np.array([1+2*r["S"] if expected[r["goruntu"]] else 0 for r in rows])
    ids = np.asarray(ids,dtype=np.int32)
    baseline.update(map50=float(native.box.map50),map50_95=float(native.box.map),
                    weighted_recall=float(weight[ids[matched & (scores>=FIXED_CONF)]].sum()/weight.sum()))
    return ids,scores,matched,baseline


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    archive = ROOT/"predictions"
    archive.mkdir(exist_ok=True)
    rows,models,old = setup()
    sources = protect(rows,models)
    protocol = {"split":"val","validation_images":826,"positive_objects":708,"negative_images":118,
                "source_images":118,"iou":IOU,"min_confidence":MIN_CONF,"fixed_confidence":FIXED_CONF,
                "weight":"1 + 2S","ultralytics":version("ultralytics"),"imgsz":512,"batch":8,
                "kullanim":"Önceki arşivler düşük güvenli adayları ve parça eşleşmelerini birlikte içermediği için yeniden çıkarım.",
                "checkpoints":{f"{m}/{s}":{"path":str(path),"sha256":sources[str(path)]} for (m,s),path in models.items()},
                "val_hashes":sources}
    lock = ROOT/"capture_protocol.json"
    if lock.exists():
        assert load_json(lock)==protocol
    else:
        write_json(lock,protocol)
    write_json(ROOT/"validation_rows.json",rows)
    old_metrics = {(r["model"],r["seed"]):r for r in old["by_seed"]}
    checks = []
    for (model,seed),file in models.items():
        name = f"{model}_{seed}"
        arrays, info = archive/f"{name}.npz", archive/f"{name}.json"
        reused = arrays.exists() and info.exists()
        if reused:
            baseline = load_json(info)
            assert baseline.pop("npz_sha256")==sha256(arrays)
        else:
            ids,scores,correct,baseline = evaluate_one(model,seed,file,rows)
            np.savez_compressed(arrays,image=ids,confidence=scores,tp=correct)
            write_json(info,{**baseline,"npz_sha256":sha256(arrays)})
        assert all(np.isclose(baseline[k],old_metrics[model,seed][k],rtol=0,atol=1e-12)
                   for k in ("map50","map50_95","precision","recall","f1","weighted_recall"))
        checks.append({"model":model,"seed":seed,"onceki_dogrulama_ile_eslesti":True,"yeniden_kullanildi":reused,**baseline})
        print(f"{model} seed {seed} · 826 doğrulama parçası, önceki 0,25 sonuçlarıyla eşleşti",flush=True)
    assert protect(rows,models)==sources
    write_json(ROOT/"capture_checks.json",checks)


if __name__=="__main__":
    main()
