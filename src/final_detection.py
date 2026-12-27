"""Dondurulmuş altı checkpoint için ortak test tespiti ve altyapı."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import box_iou

from evaluate_baseline_yolo26 import match_in_confidence_order
from generate_gaps import write_csv, write_json
from inspect_dataset import mask_plane, read_png
from prepare_final_test import CONF, CUTOFF, DATA, RAW, ROOT, WEIGHTS
from prepare_yolo_gap_pilot import patch as crop, removal_box, yolo_box


METRICS = ("map50","map50_95","precision","recall","f1","weighted_recall","high_recall")


def validate_tiles(rows):
    assert len(rows)==len({r["goruntu"] for r in rows})
    assert len(list((DATA/"images/test").glob("*.png")))==len(rows)
    assert len(list((DATA/"labels/test").glob("*.txt")))==len(rows)
    last = None
    for row in rows:
        name = row["kaynak"]
        if name != last:
            with Image.open(RAW/"test/Original"/name) as i:
                photo = np.asarray(i.convert("RGB"))
            mask = mask_plane(read_png(RAW/"test/Ground truth"/name)[0]) > 0
            last = name
        with Image.open(DATA/row["goruntu"]) as i:
            encoded = np.asarray(i)
        bounds = row["parca_sol_ust_xy"]
        tile = crop(photo,bounds)
        ref = crop(mask,bounds)
        assert encoded.shape==(512,512,3) and np.array_equal(encoded[...,0],tile[...,1])
        assert np.array_equal(encoded[...,1],cv2.cvtColor(tile,cv2.COLOR_RGB2GRAY))
        assert np.isin(encoded[...,2],(0,255)).all()
        damaged = encoded[...,2]>0
        assert not np.any(damaged & ~ref)
        deleted = ref & ~damaged
        tokens = (DATA/row["etiket"]).read_text(encoding="ascii").split()
        assert row["bolum"] == "test"
        if row["kutu_xyxy"] is None:
            assert not deleted.any() and not tokens
        else:
            assert int(deleted.sum())==row["silinen_piksel"]
            box = removal_box(deleted)
            assert tuple(row["kutu_xyxy"])==box
            assert len(tokens)==5 and tokens[0]=="0"
            assert np.allclose(list(map(float,tokens[1:])),yolo_box(box),atol=1e-8,rtol=0)
            vals = [row["baglanti"][key]["oran"] for key in ("yerel_64","yerel_128","yerel_256","global")]
            assert np.isclose(row["S"],sum(vals)/4,rtol=0,atol=1e-12)
            assert np.isclose(row["w"],1+2*row["S"],rtol=0,atol=1e-12)


class Capture(DetectionValidator):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.items = {}

    def _process_batch(self,preds,batch):
        native = super()._process_batch(preds,batch)
        key = Path(batch["im_file"]).resolve().relative_to(DATA.resolve()).as_posix()
        assert key not in self.items and len(batch["cls"])<=1
        scores = preds["conf"].detach().cpu().numpy()
        matched = match_in_confidence_order(box_iou(batch["bboxes"],preds["bboxes"]).cpu().numpy(),scores)
        valid = scores>=CONF
        output = preds["bboxes"].detach().cpu().numpy()[valid].tolist()
        for box, score in zip(output,scores[valid],strict=True):
            box.append(float(score))
        self.items[key] = (scores,native["tp"],int(matched[valid].sum()),int(valid.sum()),output,len(batch["cls"]))
        return native


def rate(a,b):
    return a/b if b else None


def score_totals(rows):
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    gt = sum(r["gt"] for r in rows)
    high = [r for r in rows if r["yuksek"]]
    return {"tp":tp,"fp":fp,"fn":gt-tp,"precision":rate(tp,tp+fp),"recall":rate(tp,gt),
            "f1":rate(2*tp,tp+fp+gt),"weighted_recall":rate(sum(r["ortak_w"]*r["tp"] for r in rows),
                                                               sum(r["ortak_w"] for r in rows)),
            "high_recall":rate(sum(r["tp"] for r in high),len(high))}


def group_labels(row):
    diameter = row.get("cap_piksel")
    if diameter is None:
        return ()
    band = "7–<12" if diameter < 12 else "12–<19" if diameter < 19 else "19–28"
    return (("tur",row["tur"]),("boyut",row["boyut"]),("cap_px",band),
            ("onem","yuksek" if row["S"]>=CUTOFF else "diger"))


def evaluate(rows):
    validate_tiles(rows)
    write_json(ROOT/"dataset_validation.json",{"channels":["yesil","gri","bozulmus_maske"],
               "tiles":len(rows),"labels_verified":len(rows),"negatives":sum(r["kutu_xyxy"] is None for r in rows),
               "regenerated_test_samples_after_predictions":False})
    detection, per_image, subgroup, payload = [], [], [], {}
    for (model,seed), weights in WEIGHTS.items():
        holders = []
        def factory(*args,**kwargs):
            detector = Capture(*args,**kwargs)
            holders.append(detector)
            return detector
        metrics = YOLO(str(weights)).val(validator=factory,data=str(DATA/"data.yaml"),split="test",
                  imgsz=512,batch=8,device=0,workers=2,conf=.001,plots=False,exist_ok=True,
                  project=str(ROOT/"validation"),name=f"{model}_{seed}")
        items = holders[0].items
        assert items.keys()=={row["goruntu"] for row in rows}
        groups = sorted({row["bootstrap_kume"] for row in rows})
        index = {group:i for i,group in enumerate(groups)}
        by_image = {row["goruntu"]:row for row in rows}
        scores, native, source_ids = [], [], []
        owned, parts, boxes = [], {}, {}
        for key,(confidence,tp_native,tp,count,found,gt) in items.items():
            row = by_image[key]
            assert gt==int(row["kutu_xyxy"] is not None)
            scores.extend(confidence.tolist())
            native.extend(tp_native.tolist())
            source_ids.extend([index[row["bootstrap_kume"]]]*len(confidence))
            x,y = row["parca_sol_ust_xy"]
            boxes[key] = [[x+a,y+b,x+c,y+d,s] for a,b,c,d,s in found]
            sample = {"model":model,"seed":seed,"goruntu":key,"kaynak":row["kaynak"],
                      "kume":row["bootstrap_kume"],"tur":row.get("tur","negatif"),"boyut":row.get("boyut"),
                      "cap_piksel":row.get("cap_piksel"),"S":row.get("S"),"gt":gt,"tp":tp,"fp":count-tp,
                      "ortak_w":1+2*row["S"] if gt else 0,"yuksek":gt>0 and row["S"]>=CUTOFF}
            owned.append(sample)
            for attribute, label in group_labels(row):
                parts.setdefault((attribute,label),[]).append(sample)
        for (attribute,label),samples in parts.items():
            totals = score_totals(samples)
            subgroup.append({"asama":"tespit","model":model,"seed":seed,"surum":None,
                             "grup":attribute,"deger":label,"n":len(samples),"tp":totals["tp"],
                             "recall":totals["recall"],"weighted_recall":totals["weighted_recall"],
                             "basarili":None,"basari_orani":None})
        scores = np.asarray(scores)
        order = np.argsort(-scores,kind="stable")
        ID = f"{model}_{seed}"
        np.savez_compressed(ROOT/f"ap_{ID}.npz",tp=np.asarray(native,dtype=bool).reshape(-1,10)[order],
                            clusters=np.asarray(source_ids,dtype=np.int32)[order], confidence=scores[order])
        if seed==42:
            payload[model] = boxes
        per_image.extend(owned)
        detection.append({"model":model,"seed":seed,"n":len(owned),"gt":sum(r["gt"] for r in owned),
                          "map50":float(metrics.box.map50),"map50_95":float(metrics.box.map),**score_totals(owned)})
        print(f"Tespit tamamlandı · {model} seed {seed} · {len(items)} parça",flush=True)
    write_csv(ROOT/"detection_comparison.csv",detection,list(detection[0]))
    write_json(ROOT/"seed42_boxes.json",payload)
    return detection,per_image,subgroup
