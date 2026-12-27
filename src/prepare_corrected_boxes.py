"""Dondurulmuş seed 42 tahminlerini doğru tam maske koordinatlarında hazırlar."""

from pathlib import Path

import numpy as np
from ultralytics import YOLO
from ultralytics.utils.metrics import compute_ap

from final_detection import Capture, score_totals
from generate_gaps import write_csv, write_json
from prepare_final_test import CONF, CUTOFF, DATA, MODELS, PROJECT_ROOT, ROOT, WEIGHTS, config
from repair_box_coordinates import TileGeometry, network_to_tile, tile_to_mask
from train_baseline_yolo26 import load_json

OUTPUT = ROOT.with_name("final_test_corrected")
FULL_HW = (2048,2048)


class CorrectedCapture(Capture):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.original_tiles = {}

    def _process_batch(self,preds,batch):
        native = super()._process_batch(preds,batch)
        key = Path(batch["im_file"]).resolve().relative_to(DATA.resolve()).as_posix()
        geometry = TileGeometry.from_validator(batch)
        tile = network_to_tile(self.items[key][4],geometry)
        valid = preds["conf"]>=CONF
        official = self.scale_preds(preds,batch)["bboxes"][valid].cpu().numpy()
        assert np.allclose(np.asarray(tile).reshape(-1,5)[:,:4],official,rtol=0,atol=1e-4)
        self.original_tiles[key] = (tile,geometry,tuple(batch["imgsz"]))
        return native


def validate_prediction_path(model, weights):
    # predict() koordinatları özgün parçadadır. İlk arşiv grubunun tamamını denetle.
    data = DATA.with_name("yolo_gap_full")
    rows = [r for r in load_json(data/"annotations.json") if r["bolum"]=="val"][:32]
    archived = load_json(ROOT.with_name("repair_optimization")/"validation_boxes.json")[model]
    iterator = YOLO(str(weights)).predict([str(data/r["goruntu"]) for r in rows],stream=True,
                                          conf=CONF,imgsz=512,device=0,batch=8,verbose=False)
    size,max_error = 0,0.
    for row,result in zip(rows,iterator,strict=True):
        original = [b[:5] for b in result.boxes.data.cpu().tolist() if b[5]==0]
        full = tile_to_mask(original,row["parca_sol_ust_xy"],result.orig_shape,FULL_HW)
        expected = archived[row["goruntu"]]
        assert len(full)==len(expected)
        if full:
            error = np.abs(np.asarray(full)-expected)
            assert float(error[:,:4].max())<.05 and float(error[:,4].max())<.001
            max_error = max(max_error,float(error[:,:4].max()))
        size += len(full)
    return {"model":model,"parca":len(rows),"kutu":size,"azami_koordinat_farki_px":max_error}


def archived_detection_check(detection,parts):
    evidence = []
    for record in detection:
        model,seed = record["model"],record["seed"]
        own = [r for r in parts if (r["model"],r["seed"])==(model,seed)]
        with np.load(ROOT/f"ap_{model}_{seed}.npz") as archive:
            matrix = archive["tp"]
        ranks = np.arange(1,len(matrix)+1)
        aps = [compute_ap(col.cumsum()/record["gt"],col.cumsum()/ranks)[0] for col in matrix.T]
        values = {"map50":aps[0],"map50_95":float(np.mean(aps)),**score_totals(own)}
        assert all(np.isclose(v,record[k],rtol=0,atol=1e-12) for k,v in values.items())
        evidence.append({"model":model,"seed":seed,"parca":len(own),"kayitla_eslesti":True,**values})
    return evidence


def prepare(rows):
    OUTPUT.mkdir(parents=True,exist_ok=True)
    protocol = load_json(ROOT/"frozen_protocol.json")
    assert config()==protocol
    detection,parts,_ = load_json(ROOT/"detection_stage.json")
    evidence = archived_detection_check(detection,parts)
    previous = load_json(ROOT/"seed42_boxes.json")
    row_index = {r["goruntu"]:r for r in rows}
    payload,network_payload,geometry_payload = {},{},{}
    measures,val_checks = [],[]
    for model in MODELS:
        checkpoint = WEIGHTS[model,42]
        holders = []

        def factory(*args,**kwargs):
            capture = CorrectedCapture(*args,**kwargs)
            holders.append(capture)
            return capture

        metrics = YOLO(str(checkpoint)).val(validator=factory,data=str(DATA/"data.yaml"),split="test",
                    imgsz=512,batch=8,device=0,workers=2,conf=.001,plots=False,exist_ok=True,
                    project=str(OUTPUT/"validation"),name=f"{model}_42")
        capture = holders[0]
        assert capture.items.keys()==row_index.keys()
        owned = {r["goruntu"]:r for r in parts if r["model"]==model and r["seed"]==42}
        point = next(r for r in detection if r["model"]==model and r["seed"]==42)
        assert np.allclose([metrics.box.map50,metrics.box.map],[point["map50"],point["map50_95"]],rtol=0,atol=1e-12)
        confidences,native_matches,boxes,network,geometries = [],[],{},{},{}
        for key,item in capture.items.items():
            conf,native,tp,count,raw,gt = item
            row = row_index[key]
            r = owned[key]
            assert (tp,count-tp,gt)==(r["tp"],r["fp"],r["gt"])
            confidences.extend(conf)
            native_matches.extend(native.tolist())
            x,y = row["parca_sol_ust_xy"]
            tile,geometry,tensor = capture.original_tiles[key]
            original_projection = [[a+x,b+y,c+x,d+y,s] for a,b,c,d,s in raw]
            assert np.allclose(original_projection,previous[model][key],rtol=0,atol=1e-8)
            assert geometry.tile_hw==(512,512)
            boxes[key] = tile_to_mask(tile,(x,y),geometry.tile_hw,FULL_HW)
            network[key] = raw
            geometries[key] = {"tile_hw":geometry.tile_hw,"ratio_yx":geometry.ratio_yx,
                               "pad_xy":geometry.pad_xy,"tensor_hw":tensor,"origin_xy":[x,y]}
            if gt and tile:
                truth = np.asarray(row["kutu_xyxy"])
                prior = np.asarray(max(original_projection,key=lambda b:b[4])[:4])-[x,y,x,y]
                fixed = np.asarray(max(tile,key=lambda b:b[4])[:4])
                measures.append({"model":model,"goruntu":key,"kaynak":row["kaynak"],
                                 **box_geometry(truth,prior,"eski"),**box_geometry(truth,fixed,"duzgun")})
        order = np.argsort(-np.asarray(confidences),kind="stable")
        with np.load(ROOT/f"ap_{model}_42.npz") as archive:
            assert np.array_equal(np.asarray(native_matches)[order],archive["tp"])
            assert np.array_equal(np.asarray(confidences)[order],archive["confidence"])
        payload[model],network_payload[model],geometry_payload[model] = boxes,network,geometries
        val_checks.append(validate_prediction_path(model,checkpoint))
        print(f"{model} seed 42 · 1.400 parça, mAP ve tespit arşivi eşleşti",flush=True)
    write_json(OUTPUT/"seed42_boxes_network.json",network_payload)
    write_json(OUTPUT/"seed42_geometry.json",geometry_payload)
    write_csv(OUTPUT/"box_alignment.csv",measures,list(measures[0]))
    write_json(OUTPUT/"detection_integrity.json",{"altı_checkpoint_arsiv":evidence,"seed42_ham_tahmin_ayni":True,
              "seed42_tp_fp_fn_ve_ap_dizileri_ayni":True,"predict_entegrasyon":val_checks})
    write_json(OUTPUT/"seed42_boxes.json",payload)
    return payload


def box_geometry(truth, box, prefix):
    overlap = np.prod(np.maximum(0,np.minimum(truth[2:],box[2:])-np.maximum(truth[:2],box[:2])))
    union = np.prod(truth[2:]-truth[:2])+np.prod(box[2:]-box[:2])-overlap
    dx,dy = ((box[:2]+box[2:])-(truth[:2]+truth[2:]))/2
    return {f"{prefix}_iou":float(overlap/union),f"{prefix}_dx":float(dx),f"{prefix}_dy":float(dy)}


if __name__=="__main__":
    prepare(load_json(DATA/"annotations.json"))
