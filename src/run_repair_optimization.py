"""Ayarları eğitimde sabitler, iki onarımı aynı doğrulama kutularıyla sınar."""

import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from time import perf_counter

import cv2
import numpy as np

from analyze_structural_impact import pair_loss, within_radius
from analyze_topology import TRAIN_DIR, analyze_mask
from evaluate_lambda_optimization import MODEL_RUNS
from generate_gaps import write_csv, write_json
from inspect_dataset import PROJECT_ROOT, png_paths
from prepare_yolo_gap_pilot import sha256, snapshot
from repair_vessels import Parameters as OriginalParameters, repair_vessels as old_repair, bounds
from repair_vessels_v2 import Parameters, repair_vessels
from run_vessel_repair import (
    CONFIDENCE, DATA, RADII, all_rows, measures, prepare_input, source_data, summarize, wrong_connections,
)
from train_baseline_yolo26 import load_json

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ROOT = PROJECT_ROOT / "runs" / "repair_optimization"
ARCHIVE = ROOT.parent / "vessel_repair"
MODELS = {"standart": MODEL_RUNS["Standart"][0] / "weights/best.pt",
          "lambda_8": MODEL_RUNS["λ=8"][0] / "weights/best.pt"}
CUTOFF = .32336
PRESETS = {
    "kati": Parameters(.74, .12, .50, .68, .80),
    "dengeli": Parameters(.69, .09, .36, .60, .82),
    "ince": Parameters(.68, .10, .32, .56, .72),
    "esnek": Parameters(.65, .08, .29, .54, .86),
}


def old_rejections(audit):
    results = {}
    for model in sorted({row["model"] for row in audit}):
        boxes = [d for row in audit if row["model"] == model for d in row["kararlar"]]
        candidates = [a for d in boxes for a in d["adaylar"]]
        directions = Counter()
        for row in candidates:
            if row["durum"] == "yon_veya_kalinlik_uyumsuz":
                direction = min(row["yon_kosinusu"]) < .30
                thickness = row["kalinlik_orani"] < .45
                key = "ikisi" if direction and thickness else ("yalniz_yon" if direction else "yalniz_kalinlik")
                assert direction or thickness
                directions[key] += 1
        results[model] = {"kutu": len(boxes), "aday": len(candidates), "yon_kalinlik": dict(directions),
                          "aday_nedenleri": dict(Counter(a["durum"] for a in candidates)),
                          "kutu_nedenleri": dict(Counter(d["neden"] for d in boxes))}
    return results


def predict(rows):
    from ultralytics import YOLO

    result = {}
    for name, weights in MODELS.items():
        model = YOLO(str(weights))
        result[name] = {}
        for at in range(0, len(rows), 32):
            part = rows[at:at+32]
            outputs = model.predict([str(DATA/r["goruntu"]) for r in part], stream=True,
                                    conf=CONFIDENCE, imgsz=512, device=0, batch=8, verbose=False)
            for row, pred in zip(part, outputs, strict=True):
                x, y = row["parca_sol_ust_xy"]
                assert pred.orig_shape == (512, 512)
                result[name][row["goruntu"]] = [[a+x, b+y, c+x, d+y, s]
                    for a,b,c,d,s,label in pred.boxes.data.cpu().tolist() if label == 0]
        print(f"{name} · {len(rows)} görüntü · {sum(map(len,result[name].values()))} kutu", flush=True)
    return result


def connectivity_context(damaged, ref_labels, ref_skeleton, center):
    points = np.argwhere(damaged & ref_skeleton)
    coords = tuple(points.T)
    subsets = {"global": np.ones(len(points), bool)}
    if center is not None:
        subsets.update({str(r): within_radius(points, np.asarray(center[::-1]), r) for r in RADII})
    return coords, ref_labels[coords], subsets


def losses(mask, context):
    coords, ref, subsets = context
    labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[1][coords]
    return {key: pair_loss(ref[subset], labels[subset])["oran"] if subset is not None else None
            for key in ("global", *map(str, RADII)) for subset in [subsets.get(key)]}


def outcome(row, before, after, decisions, ref, ref_labels, original_losses, repaired_losses):
    assert not (before & ~after).any()
    delta = after & ~before
    restored, false = int((delta & ref).sum()), int((delta & ~ref).sum())
    wrong, uncertain = wrong_connections(decisions, ref_labels)
    accepted = sum(d["kabul"] for d in decisions)
    if row["kutu_xyxy"] is None:
        status = "gereksiz_onarim" if accepted else "negatif_korundu"
    elif not decisions:
        status = "tespit_yok"
    elif not accepted:
        status = "reddedildi"
    elif restored and not wrong and not uncertain and original_losses["global"] > repaired_losses["global"]:
        status = "basarili"
    else:
        status = "basarisiz"
    return {"sonuc": status, "kutu": len(decisions), "kabul": accepted, "ret": len(decisions)-accepted,
            "geri_kazanilan": restored, "yanlis_piksel": false, "yanlis_baglanti": wrong,
            "belirsiz_baglanti": uncertain, "silinen_piksel": row.get("silinen_piksel", 0)}


def calibration(rows, plan):
    predictions = predict(rows)
    write_json(ROOT / "calibration_predictions.json", predictions)
    totals = {name: Counter() for name in PRESETS}
    for row in rows:
        photo, ref, topo, labels = source_data(row["kaynak"])
        damaged = prepare_input(row, ref)
        context = connectivity_context(damaged, labels, topo[0], None)
        initial = losses(damaged, context)
        for name, param in PRESETS.items():
            for model in MODELS:
                after, audit = repair_vessels(photo, damaged, predictions[model][row["goruntu"]], param)
                end = losses(after, context) if any(d["kabul"] for d in audit) else initial
                case = outcome(row, damaged, after, audit, ref, labels, initial, end)
                totals[name].update({k: case[k] for k in (
                    "geri_kazanilan", "yanlis_piksel", "yanlis_baglanti", "belirsiz_baglanti",
                )})
                totals[name][case["sonuc"]] += 1
    eligible = sum(row["kutu_xyxy"] is not None for row in rows) * len(MODELS)
    trials = []
    for name, count in totals.items():
        recovered = count["geri_kazanilan"]
        precision = recovered / max(1, recovered + count["yanlis_piksel"])
        success = count["basarili"] / eligible
        harmonic = 2*precision*success / (precision+success) if precision+success else 0.
        trials.append({"ad": name, **count, "pozitif": eligible, "basari_orani": success,
                       "dogru_ekleme_orani": precision, "harmonik": harmonic})
    winner = min(trials, key=lambda row: (
        row["yanlis_baglanti"] + row["belirsiz_baglanti"], row.get("gereksiz_onarim", 0),
        -row["harmonik"], row["yanlis_piksel"],
    ))
    assert plan["presets"][winner["ad"]] == asdict(PRESETS[winner["ad"]])
    frozen = {"secim": winner["ad"], "parametreler": plan["presets"][winner["ad"]],
              "denemeler": trials, "arama_sha256": sha256(ROOT/"search_plan.json")}
    write_json(ROOT/"frozen.json", frozen)
    return frozen


def source_job(job):
    cv2.setNumThreads(1)
    rows, predictions, new, old = job
    records, audits = [], []
    for row in rows:
        photo, ref, rt, labels = source_data(row["kaynak"])
        damaged = prepare_input(row, ref)
        before = rt if row["kutu_xyxy"] is None else analyze_mask(damaged)
        context = connectivity_context(damaged, labels, rt[0], row.get("merkez_xy"))
        initial = losses(damaged, context)
        stats = measures(damaged, before, ref, rt)
        for model in MODELS:
            boxes = predictions[model][row["goruntu"]]
            for version, fun, param in (("v1", old_repair, old), ("v2", repair_vessels, new)):
                repaired, decisions = fun(photo, damaged, boxes, param)
                changed = any(d["kabul"] for d in decisions)
                after = measures(repaired, analyze_mask(repaired), ref, rt) if changed else stats
                end = losses(repaired, context) if changed else initial
                result = outcome(row, damaged, repaired, decisions, ref, labels, initial, end)
                key = {"goruntu": row["goruntu"], "model": model, "surum": version}
                audits.append({**key, "kararlar": decisions})
                records.append({
                    **key, "kaynak": row["kaynak"], "tur": row.get("tur", "negatif"),
                    "onem": ("negatif" if row["kutu_xyxy"] is None else
                              "yuksek" if row["S"] >= CUTOFF else "diger"), **result,
                    **{f"{state}_{k}": v for state, values in (("once", stats), ("sonra", after))
                       for k, v in values.items()},
                    **{f"{state}_kayip_{k}": v for state, values in (("once", initial), ("sonra", end))
                       for k, v in values.items()},
                })
    return records, audits


def summary_and_groups(records, audits):
    summaries, groups = {}, []
    for model in MODELS:
        summaries[model] = {}
        for version in ("v1", "v2"):
            match = [r for r in records if r["model"]==model and r["surum"]==version]
            lookup = [a for a in audits if a["model"]==model and a["surum"]==version]
            assert len(match)==826
            combined = summarize(match, lookup)
            totals = combined["toplamlar"]
            combined["yanlis_ekleme_orani"] = totals["yanlis_piksel"]/max(
                1, totals["yanlis_piksel"]+totals["geri_kazanilan"])
            combined["aday_retleri"] = dict(Counter(a["durum"] for r in lookup for d in r["kararlar"]
                                                   for a in d["adaylar"]))
            combined["kabul_edilen_yollar"] = dict(Counter(d["secilen"].get("yol", "dogru")
                for r in lookup for d in r["kararlar"] if d["kabul"]))
            summaries[model][version] = combined
            subsets = {"tum_pozitif": lambda r:r["tur"]!="negatif"}
            subsets.update({kind:(lambda r, kind=kind:r["tur"]==kind) for kind in ("normal","dallanma_yakini")})
            subsets.update({kind:(lambda r, kind=kind:r["onem"]==kind) for kind in ("yuksek","diger")})
            for name, use in subsets.items():
                part = [r for r in match if use(r)]
                success = sum(r["sonuc"]=="basarili" for r in part)
                groups.append({"model":model,"surum":version,"grup":name,"n":len(part),
                               "basarili":success,"oran":success/len(part)})
    return summaries, groups


def drawings(rows, results, predictions, new, old):
    decision_lookup = {(a["goruntu"], a["model"]): a["kararlar"]
                       for a in load_json(ROOT/"decisions.json") if a["surum"]=="v2"}
    for model in MODELS:
        lookup = {r["goruntu"]:r for r in rows}
        candidates = [r for r in results if r["surum"]=="v2" and r["model"]==model]
        v1_success = {r["goruntu"] for r in results
                      if r["surum"]=="v1" and r["model"]==model and r["sonuc"]=="basarili"}
        selection = []
        checks = (
            lambda r: r["sonuc"]=="basarili" and any(
                d["kabul"] and d["secilen"]["yol"].startswith("bezier")
                for d in decision_lookup[r["goruntu"], model]),
            lambda r: r["sonuc"]=="basarisiz",
            lambda r: r["sonuc"]=="reddedildi" and any(
                d["neden"]=="benzer_guvenli_adaylar"
                for d in decision_lookup[r["goruntu"], model]),
            lambda r: r["sonuc"]=="reddedildi" and r["goruntu"] in v1_success,
            lambda r: r["sonuc"]=="tespit_yok",
            lambda r: r["sonuc"]=="negatif_korundu" and int(r["kutu"])>0,
        )
        for use in checks:
            found = next((r for r in candidates if use(r)), None)
            if found and found not in selection:
                selection.append(found)
        fig, axes = plt.subplots(len(selection), 4, figsize=(11, 2.9*len(selection)),
                                 squeeze=False, layout="constrained")
        fig.suptitle(f"{model} · Onarım örnekleri")
        for row_axes, example in zip(axes, selection, strict=True):
            row = lookup[example["goruntu"]]
            photo, ref, _, _ = source_data(row["kaynak"])
            damaged = prepare_input(row, ref)
            boxes = predictions[model][row["goruntu"]]
            v1, _ = old_repair(photo, damaged, boxes, old)
            v2, audit = repair_vessels(photo, damaged, boxes, new)
            if boxes:
                left, top, right, bottom = bounds(boxes[0][:4], 42, ref.shape)
            elif row.get("merkez_xy"):
                x, y = row["merkez_xy"]  # Yalnız değerlendirme görselini yakınlaştır.
                left, top, right, bottom = bounds((x, y, x+1, y+1), 54, ref.shape)
            else:
                left, top = row["parca_sol_ust_xy"]
                right, bottom = left+512, top+512
            roi = np.s_[top:bottom,left:right]
            def overlay(after):
                rgb = np.repeat((damaged[roi].astype(np.uint8)*225)[...,None],3,axis=2)
                rgb[(after & ~damaged & ref)[roi]]=(56,235,145)
                rgb[(after & ~ref)[roi]]=(255,78,67)
                return rgb
            for ax, panel, title in zip(row_axes, (photo[roi], overlay(v1), overlay(v2), ref[roi]),
                                        ("Fotoğraf ve kutu","V1 eklemeleri","V2 eklemeleri","Referans"), strict=True):
                ax.imshow(panel,cmap="gray",interpolation="nearest")
                ax.set_title(title,fontsize=9)
                ax.axis("off")
            for x,y,xx,yy,_ in boxes:
                row_axes[0].add_patch(Rectangle((x-left,y-top),xx-x,yy-y,fill=False,ec="#ffcf4a"))
            for decision in audit:
                for proposal in sorted((a for a in decision["adaylar"] if "yol_noktalari_xy" in a),
                                       key=lambda a:-a["puan"])[:3]:
                    xy=np.asarray(proposal["yol_noktalari_xy"])
                    row_axes[0].plot(xy[:,0]-left,xy[:,1]-top,color="#55e5ff",alpha=.8,lw=1)
            caption = "V1 başarılı · V2 ret" if example["sonuc"]=="reddedildi" and row["goruntu"] in v1_success else example["sonuc"]
            row_axes[0].text(.02,.02,caption,transform=row_axes[0].transAxes,color="white",
                             fontsize=8,bbox={"fc":"black","alpha":.65})
        fig.savefig(ROOT/f"{model}_ornekler.png",dpi=210,facecolor="white")
        plt.close(fig)


def main():
    if ROOT.exists() and (ROOT/"summary.json").exists():
        raise FileExistsError(f"Mevcut deney sonuçları korunuyor: {ROOT}")
    started = perf_counter()
    ROOT.mkdir(parents=True,exist_ok=True)
    rows = all_rows()
    prior = load_json(ROOT.parent/"lambda_optimization/sonuclar.json")
    model_hashes = {model:sha256(path) for model,path in MODELS.items()}
    assert model_hashes == {model:prior["audit"][label]["best_sha256"]
                            for model,label in (("standart","Standart"),("lambda_8","λ=8"))}
    manifest_hash = sha256(DATA/"annotations.json")
    assert manifest_hash == prior["data_annotation_sha256"]
    photos, masks = (png_paths(TRAIN_DIR / f) for f in ("Original","Ground truth"))
    initial_files = snapshot(photos,masks)
    expected = load_json(ROOT.parent/"structural_yolo26/input_integrity.json")["training_source_hashes"]
    assert initial_files == expected

    diagnostics = old_rejections(load_json(ARCHIVE/"decisions.json"))
    write_json(ROOT/"onceki_ret_analizi.json",diagnostics)
    cases = sorted({r["kaynak"] for r in rows if r["bolum"]=="train"})
    sources = sorted(np.random.default_rng(1508).choice(cases, 12, replace=False).tolist())
    selected = [r for r in rows if r["bolum"]=="train" and r["kaynak"] in sources]
    assert len(selected)==84
    plan = {"seed":1508,"train_sources":sources,"n":len(selected),"yolo_conf":CONFIDENCE,
            "presets":{name:asdict(params) for name,params in PRESETS.items()},
            "secim":"Önce yanlış veya belirsiz bağlantı, sonra negatif onarım en düşük; "
                    "ardından başarı oranı ile doğru eklenen piksel oranının harmonik ortalaması en yüksek."}
    plan_path = ROOT/"search_plan.json"
    if plan_path.exists():
        assert load_json(plan_path)==plan
    else:
        write_json(plan_path,plan)
    frozen_path = ROOT/"frozen.json"
    frozen = load_json(frozen_path) if frozen_path.exists() else calibration(selected,plan)
    frozen_hash = sha256(frozen_path)
    assert frozen["arama_sha256"]==sha256(plan_path)
    print(f"Doğrulama öncesi sabitlendi · {frozen['secim']} · {frozen_hash}",flush=True)
    new = Parameters(**frozen["parametreler"])
    old = OriginalParameters(**load_json(ARCHIVE/"calibration.json")["parametreler"])
    val = [r for r in rows if r["bolum"]=="val"]
    assert len(val)==826 and len({r["kaynak"] for r in val})==118
    predictions = predict(val)
    write_json(ROOT/"validation_boxes.json",predictions)
    sources = {}
    for row in val:
        sources.setdefault(row["kaynak"],[]).append(row)
    jobs=[(group,{m:{r["goruntu"]:predictions[m][r["goruntu"]] for r in group} for m in MODELS},new,old)
          for group in sources.values()]
    records,audits=[],[]
    with ProcessPoolExecutor(max_workers=min(4,os.cpu_count() or 1)) as pool:
        for index,(out,audit) in enumerate(pool.map(source_job,jobs),1):
            records.extend(out)
            audits.extend(audit)
            if index%15==0:
                print(f"{index}/{len(jobs)} kaynak değerlendirildi",flush=True)
    assert len(records)==len(audits)==3304
    summaries, groups = summary_and_groups(records,audits)
    assert snapshot(photos,masks)==initial_files
    assert sha256(frozen_path)==frozen_hash and sha256(DATA/"annotations.json")==manifest_hash
    assert all(sha256(MODELS[k])==v for k,v in model_hashes.items())
    write_csv(ROOT/"metrics.csv",records,list(records[0]))
    write_csv(ROOT/"groups.csv",groups,list(groups[0]))
    write_json(ROOT/"decisions.json",audits)
    drawings(val,records,predictions,new,old)
    write_json(ROOT/"summary.json",{"n":826,"sources":118,"cutoff":CUTOFF,"yolo_conf":CONFIDENCE,
              "frozen_sha256":frozen_hash,"v1":asdict(old),"v2":asdict(new),"models":summaries,
              "model_sha256":model_hashes,"raw_training_files_checked":2*len(initial_files),
              "seconds":perf_counter()-started})
    print(f"Tamamlandı · {ROOT}",flush=True)


if __name__=="__main__":
    main()
