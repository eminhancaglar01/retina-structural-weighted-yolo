"""Doğrulama arşivini yeniden kullanır ve eksik kutu koordinatlarını tamamlar."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou

OUT = Path(__file__).resolve().parents[1]/"runs/final_improvement/error_analysis"

from capture_confidence_validation import DATA, ROOT, ConfidenceValidator, protect, setup
from evaluate_baseline_yolo26 import MIN_CONF
from generate_gaps import write_json
from repair_box_coordinates import TileGeometry, network_to_tile
from train_baseline_yolo26 import load_json, sha256


class BoxValidator(ConfidenceValidator):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.boxes = {}

    def _process_batch(self,preds,batch):
        result = super()._process_batch(preds,batch)
        key = Path(batch["im_file"]).resolve().relative_to(DATA.resolve()).as_posix()
        network = np.column_stack([preds["bboxes"].cpu().numpy(),preds["conf"].cpu().numpy()])
        geometry = TileGeometry.from_validator(batch)
        original = network_to_tile(network,geometry)
        official = self.scale_preds(preds,batch)["bboxes"].cpu().numpy()
        assert np.allclose(np.asarray(original).reshape(-1,5)[:,:4],official,rtol=0,atol=1e-4)
        ious = box_iou(batch["bboxes"],preds["bboxes"]).cpu().numpy().reshape(-1).tolist()
        target = batch["bboxes"].cpu().numpy()
        restored_target = network_to_tile(np.column_stack([target,np.ones(len(target))]),geometry)
        self.boxes[key] = {"kutular":original,"iou":ious,"hedef":restored_target[0][:4] if restored_target else None,
                          "parca_hw":list(geometry.tile_hw),"tensor_hw":list(batch["imgsz"]),
                          "padding_xy":list(geometry.pad_xy),"olcek_yx":list(geometry.ratio_yx)}
        return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows,models,old = setup()
    protected = protect(rows,models)
    assert rows==load_json(ROOT/"validation_rows.json")
    archive = ROOT/"predictions"
    expected = {r["goruntu"]:r["kutu_xyxy"] is not None for r in rows}
    history = {(r["model"],r["seed"]):r for r in old["by_seed"]}
    checks = []
    for (model,seed),weights in models.items():
        tag = f"{model}_{seed}"
        path = archive/f"{tag}.npz"
        assert sha256(path)==load_json(path.with_suffix(".json"))["npz_sha256"]
        with np.load(path) as data:
            ids,scores,tp = (data[k] for k in ("image","confidence","tp"))
        holders = []

        def factory(*args,**kwargs):
            val = BoxValidator(*args,**kwargs)
            val.expected = expected
            holders.append(val)
            return val

        with patch("ultralytics.data.dataset.save_dataset_cache_file",
                   side_effect=RuntimeError("Mevcut doğrulama önbelleği korunuyor.")):
            metrics = YOLO(str(weights)).val(validator=factory,data=str(DATA/"data.yaml"),split="val",
                imgsz=512,device=0,batch=8,workers=2,conf=MIN_CONF,plots=False,exist_ok=True,
                project=str(OUT/"validation"),name=tag)
        ref = history[model,seed]
        assert np.allclose([metrics.box.map50,metrics.box.map],[ref["map50"],ref["map50_95"]],rtol=0,atol=1e-12)
        val = holders[0]
        assert val.seen==826 and val.ground_truths==708 and val.boxes.keys()==expected.keys()
        for i,r in enumerate(rows):
            key = r["goruntu"]
            record = val.boxes[key]
            original = r["kutu_xyxy"]
            assert record["parca_hw"]==[512,512]
            assert (record["hedef"] is None)==(original is None)
            if original is not None:
                assert np.allclose(record["hedef"],original,rtol=0,atol=1e-4)
            selected = ids==i
            assert np.array_equal(np.array([b[4] for b in record["kutular"]]),scores[selected])
            assert np.array_equal(np.array([flag for _,flag in val.by_image[key]],dtype=bool),tp[selected])
            record["tp"] = tp[selected].tolist()
        write_json(OUT/f"kutular_{tag}.json",val.boxes)
        checks.append({"model":model,"seed":seed,"sha256":sha256(weights),"parca":len(val.boxes),
                       "aday":len(scores),"guven_eslesme_arsivle_ayni":True,
                       "map50":float(metrics.box.map50),"map50_95":float(metrics.box.map)})
        print(f"{tag} · kutu, güven ve eşleşme denetimi tamamlandı",flush=True)
    assert protect(rows,models)==protected
    write_json(OUT/"girdi_denetimi.json",{"kosular":checks,"korunan_girdi_sayisi":len(protected),
                "kaynak":"runs/confidence_analysis/predictions","koordinat_kaynagi":"Doğrulama yeniden çıkarımı",
                "split":"val","eski_girdiler_degismedi":True})


if __name__=="__main__":
    main()
