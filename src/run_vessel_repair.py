"""Aynı onarım algoritmasıyla iki YOLO modelini FIVES doğrulamasında ölçer."""

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from analyze_structural_impact import pair_loss, within_radius
from analyze_topology import TRAIN_DIR, analyze_mask
from generate_gaps import write_csv, write_json
from inspect_dataset import PROJECT_ROOT, mask_plane, read_png
from prepare_yolo_gap_full import OUTPUT as DATA
from repair_vessels import Parameters, bounds, repair_vessels

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ROOT = PROJECT_ROOT / "runs" / "vessel_repair"
MODELS = {name: PROJECT_ROOT / "runs" / folder / "main" / "weights" / "best.pt"
          for name, folder in (("standart", "baseline_yolo26"), ("yapisal", "structural_yolo26"))}
PRESETS = (
    ("kati", Parameters(.74, .12, .50, .68)),
    ("dengeli", Parameters(.68, .09, .36, .60)),
    ("tum", Parameters(.63, .07, .28, .53)),
)
RADII = (64, 128, 256)
CONFIDENCE = .25


def all_rows():
    return json.loads((DATA / "annotations.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def source_data(name):
    with Image.open(TRAIN_DIR / "Original" / name) as picture:
        photo = np.asarray(picture.convert("RGB"))
    ref = mask_plane(read_png(TRAIN_DIR / "Ground truth" / name)[0]) > 0
    topology = analyze_mask(ref)
    return photo, ref, topology, cv2.connectedComponents(ref.astype(np.uint8), connectivity=8)[1]


def prepare_input(row, reference):
    # Tam deney maskesi burada hazırlanır. Onarım fonksiyonu yalnız hazırlanan maskeyi alır.
    x, y = row["parca_sol_ust_xy"]
    with Image.open(DATA / row["goruntu"]) as picture:
        cropped = np.asarray(picture)[..., 2]
    if cropped.shape != (512, 512) or not np.isin(cropped, (0, 255)).all():
        raise ValueError(f"Geçersiz çalışma maskesi kanalı: {row['goruntu']}")
    damaged = reference.copy()
    damaged[y:y+512, x:x+512] = cropped > 0
    if (damaged & ~reference).any() or int((reference & ~damaged).sum()) != row.get("silinen_piksel", 0):
        raise ValueError(f"Tam maske hazırlanırken değişen piksel sayısı yanlış: {row['goruntu']}")
    return damaged


def prediction_boxes(rows):
    from ultralytics import YOLO

    predictions = {name: {} for name in MODELS}
    for name, weights in MODELS.items():
        model = YOLO(str(weights))
        for i in range(0, len(rows), 32):
            group = rows[i:i+32]
            iterator = model.predict([str(DATA / r["goruntu"]) for r in group], stream=True,
                                     conf=CONFIDENCE, imgsz=512, device=0, batch=8, verbose=False)
            for row, output in zip(group, iterator, strict=True):
                x, y = row["parca_sol_ust_xy"]
                assert output.orig_shape == (512, 512)
                predictions[name][row["goruntu"]] = [
                    [x0 + x, y0 + y, x1 + x, y1 + y, score]
                    for x0, y0, x1, y1, score, label in output.boxes.data.cpu().tolist()
                    if label == 0
                ]
        print(f"{name}: {sum(map(len, predictions[name].values()))} kutu / {len(rows)} görüntü", flush=True)
    return predictions


def measures(mask, topology, ref, ref_topology):
    skeleton, tips, junctions, n = topology
    known_skeleton, known_tips, known_junctions, known_n = ref_topology
    foreground_sum = int(mask.sum()) + int(ref.sum())
    dice = 2 * int((mask & ref).sum()) / foreground_sum if foreground_sum else 1.0
    topology_precision = (skeleton & ref).sum() / max(1, int(skeleton.sum()))
    topology_sensitivity = (known_skeleton & mask).sum() / max(1, int(known_skeleton.sum()))
    denominator = topology_precision + topology_sensitivity
    cldice = float(2 * topology_precision * topology_sensitivity / denominator) if denominator else 0.0
    return {"dice": dice, "cldice": cldice, "bilesen_hatasi": abs(n - known_n),
            "uc_hatasi": abs(len(tips) - len(known_tips)), "dallanma_hatasi": abs(len(junctions) - len(known_junctions))}


def connectivity(before, after, ref_labels, skeleton, true_center_xy):
    # Önce ve sonra aynı korunmuş iskelet noktaları sorgulanır.
    points = np.argwhere(skeleton & before)
    coords = tuple(points.T)
    orig = ref_labels[coords]
    metrics = {}
    neighborhoods = {"global": np.ones(len(points), dtype=bool)}
    if true_center_xy is not None:
        center = np.asarray(true_center_xy[::-1])
        neighborhoods.update({str(radius): within_radius(points, center, radius) for radius in RADII})
    for state, mask in (("once", before), ("sonra", after)):
        labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[1][coords]
        for key in ("global", *map(str, RADII)):
            keep = neighborhoods.get(key)
            metrics[f"{state}_kayip_{key}"] = (pair_loss(orig[keep], labels[keep])["oran"]
                                               if keep is not None else None)
    return metrics


def wrong_connections(decisions, ref_labels):
    wrong, uncertain = 0, 0
    for decision in decisions:
        if decision["kabul"]:
            labels = [int(ref_labels[y, x]) for x, y in decision["secilen"]["uclar_xy"]]
            decision["referans_uc_bilesenleri"] = labels
            if 0 in labels:
                decision["referans_baglanti_durumu"] = "belirsiz"
                uncertain += 1
            elif labels[0] != labels[1]:
                decision["referans_baglanti_durumu"] = "yanlis_birlesme"
                wrong += 1
            else:
                decision["referans_baglanti_durumu"] = "ayni_referans_bileseni"
    return wrong, uncertain


def full_case(row, boxes, parameters, label):
    photo, reference, ref_topology, ref_labels = source_data(row["kaynak"])
    damaged = prepare_input(row, reference)
    repaired, decisions = repair_vessels(photo, damaged, boxes, parameters)
    assert not (damaged & ~repaired).any()
    added = repaired & ~damaged
    restored, false = int((added & reference).sum()), int((added & ~reference).sum())
    wrong, uncertain = wrong_connections(decisions, ref_labels)
    before = ref_topology if row["kutu_xyxy"] is None else analyze_mask(damaged)
    after = analyze_mask(repaired) if added.any() else before
    sizes = {}
    for tag, mask, topology in (("once", damaged, before), ("sonra", repaired, after)):
        sizes.update({f"{tag}_{k}": v for k, v in measures(mask, topology, reference, ref_topology).items()})
    scores = connectivity(damaged, repaired, ref_labels, ref_topology[0], row.get("merkez_xy"))
    accepted = sum(decision["kabul"] for decision in decisions)
    if row["kutu_xyxy"] is None:
        outcome = "gereksiz_onarim" if accepted else "negatif_korundu"
    elif not boxes:
        outcome = "tespit_yok"
    elif not accepted:
        outcome = "reddedildi"
    elif restored and not wrong and not uncertain and scores["once_kayip_global"] > scores["sonra_kayip_global"]:
        outcome = "basarili"
    else:
        outcome = "basarisiz"
    return {"goruntu": row["goruntu"], "kaynak": row["kaynak"], "model": label,
            "tur": row.get("tur", "negatif"), "boyut": row.get("boyut"), "sonuc": outcome,
            "kutu": len(boxes), "kabul": accepted, "ret": len(boxes) - accepted,
            "geri_kazanilan": restored, "yanlis_piksel": false, "yanlis_baglanti": wrong,
            "belirsiz_baglanti": uncertain, "silinen_piksel": row.get("silinen_piksel", 0),
            **sizes, **scores}, decisions


def summarize(rows, audits):
    positive = [r for r in rows if r["tur"] != "negatif"]
    metrics = {}
    for scope, group in (("tum", rows), ("pozitif", positive)):
        metrics[scope] = {}
        for k in rows[0]:
            if k.startswith(("once_", "sonra_")):
                values = [r[k] for r in group if r[k] is not None]
                metrics[scope][k] = float(np.mean(values)) if values else None
    sums = {k: sum(r[k] for r in rows) for k in (
        "kutu", "kabul", "ret", "geri_kazanilan", "yanlis_piksel", "yanlis_baglanti", "belirsiz_baglanti", "silinen_piksel",
    )}
    return {"goruntu": len(rows), "pozitif": len(positive), "sonuclar": dict(Counter(r["sonuc"] for r in rows)),
            "ture_gore": {kind: dict(Counter(r["sonuc"] for r in rows if r["tur"] == kind))
                          for kind in ("normal", "dallanma_yakini", "negatif")},
            "toplamlar": sums, "ortalamalar": metrics,
            "kutu_nedenleri": dict(Counter(d["neden"] for detail in audits for d in detail["kararlar"])),
            "birden_cok_puanli_adayli_kutu": sum(
                sum(a["puan"] is not None for a in d["adaylar"]) > 1 for detail in audits for d in detail["kararlar"]
            ),
            "birden_cok_guvenli_adayli_kutu": sum(
                sum(a["durum"] == "aday" for a in d["adaylar"]) > 1 for detail in audits for d in detail["kararlar"]
            )}


def calibrate(rows):
    names = sorted({row["kaynak"] for row in rows if row["bolum"] == "train"})
    targets = set(np.random.default_rng(42).choice(names, 8, replace=False).tolist())
    selected = [row for row in rows if row["bolum"] == "train" and row["kaynak"] in targets]
    predictions = prediction_boxes(selected)
    attempts = []
    for name, parameters in PRESETS:
        restored = false = wrong = uncertain = unnecessary = successful = 0
        evidence = Counter()
        for row in selected:
            photo, ref, _, labels = source_data(row["kaynak"])
            damaged = prepare_input(row, ref)
            for model in MODELS:
                after, actions = repair_vessels(photo, damaged, predictions[model][row["goruntu"]], parameters)
                delta = after & ~damaged
                w, u = wrong_connections(actions, labels)
                wrong += w
                uncertain += u
                restored += int((delta & ref).sum())
                false += int((delta & ~ref).sum())
                unnecessary += row["kutu_xyxy"] is None and delta.any()
                successful += row["kutu_xyxy"] is not None and (delta & ref).any() and not (w or u)
                evidence.update(d["neden"] for d in actions)
        attempts.append({"ad": name, "parametreler": asdict(parameters), "yanlis_baglanti": wrong,
                         "belirsiz_baglanti": uncertain, "gereksiz_onarim": int(unnecessary),
                         "geri_kazanilan": restored, "yanlis_piksel": false, "faydali_goruntu": int(successful),
                         "fayda": restored - 1.5 * false, "kararlar": dict(evidence)})
    winner = min(attempts, key=lambda row: (
        row["yanlis_baglanti"] + row["belirsiz_baglanti"], row["gereksiz_onarim"], -row["fayda"],
    ))
    result = {"secim": winner["ad"], "parametreler": winner["parametreler"],
              "amac": "Yanlış/belirsiz bağlantıları, ardından negatif onarımı en aza indir; "
                      "sonra geri kazanılan piksel eksi 1,5 × hatalı piksel değerini en çok yap.",
              "kaynaklar": sorted(targets), "parca": len(selected), "yolo_guven": CONFIDENCE,
              "denemeler": attempts}
    write_json(ROOT / "calibration.json", result)
    write_json(ROOT / "calibration_predictions.json", predictions)
    return Parameters(**winner["parametreler"])


def source_job(job):
    cv2.setNumThreads(1)
    rows, predictions, parameters = job
    outcomes, audits = [], []
    for row in rows:
        for model, boxes in predictions.items():
            summary, decisions = full_case(row, boxes[row["goruntu"]], parameters, model)
            outcomes.append(summary)
            audits.append({"goruntu": row["goruntu"], "model": model, "kararlar": decisions})
    return outcomes, audits


def visual_examples(records, results, audits, predictions, parameters):
    track = {(a["goruntu"], a["model"]): a["kararlar"] for a in audits}
    by_id = {r["goruntu"]: r for r in records}
    for model in MODELS:
        own = [r for r in results if r["model"] == model]
        def ambiguous(row):
            return any(d["neden"] == "benzer_guvenli_adaylar" for d in track[row["goruntu"], model])
        find = (
            ("normal", lambda r: r["tur"] == "normal" and r["sonuc"] == "basarili"),
            ("dallanma", lambda r: r["tur"] == "dallanma_yakini" and r["sonuc"] == "basarili"),
            ("benzer adaylar · ret", ambiguous),
            ("reddedilen", lambda r: r["sonuc"] == "reddedildi"),
            ("negatif", lambda r: r["tur"] == "negatif" and r["kutu"] > 0),
        )
        selected = []
        for title, predicate in find:
            opts = [row for row in own if predicate(row)]
            if not opts and title == "negatif":
                opts = [row for row in own if row["tur"] == "negatif"]
            if opts:
                selected.append((title, opts[0]))
        fig, axes = plt.subplots(len(selected), 4, figsize=(12, len(selected)*2.9), squeeze=False,
                                 layout="constrained")
        fig.suptitle(f"FIVES · {model.capitalize()} YOLO · Damar onarımı", fontsize=16)
        for row_axes, (title, example) in zip(axes, selected, strict=True):
            row = by_id[example["goruntu"]]
            photo, ref, _, _ = source_data(row["kaynak"])
            damaged = prepare_input(row, ref)
            boxes = predictions[model][row["goruntu"]]
            after, decisions = repair_vessels(photo, damaged, boxes, parameters)
            if boxes:
                window = bounds(boxes[0][:4], 48, ref.shape)
            else:
                x, y = row["parca_sol_ust_xy"]
                window = (x, y, x+512, y+512)
            x0, y0, x1, y1 = window
            roi = np.s_[y0:y1, x0:x1]
            overlay = np.repeat((after[roi].astype(np.uint8)*225)[..., None], 3, axis=2)
            overlay[(after & ~damaged & ref)[roi]] = (62, 230, 145)
            overlay[(after & ~ref)[roi]] = (255, 74, 74)
            features = ("Fotoğraf ve YOLO kutusu", "Bozulmuş maske ve adaylar",
                        "Onarım · yeşil damar · kırmızı arka plan", "Referans · değerlendirme")
            for ax, panel, text in zip(row_axes, (photo[roi], damaged[roi], overlay, ref[roi]), features, strict=True):
                ax.imshow(panel, cmap="gray", interpolation="nearest")
                ax.axis("off")
                ax.set_title(text, fontsize=9)
            for bx, by, ex, ey, _ in boxes:
                row_axes[0].add_patch(Rectangle((bx-x0, by-y0), ex-bx, ey-by,
                                                fill=False, ec="#ffd94e", lw=1.2))
            for decision in decisions:
                for item in decision["adaylar"]:
                    if item["puan"] is None:
                        continue
                    (ax, ay), (bx, by) = item["uclar_xy"]
                    is_selected = item is decision["secilen"]
                    row_axes[1].plot([ax-x0, bx-x0], [ay-y0, by-y0], color="#4aefaf" if is_selected else "#ffb04a",
                                     lw=1.5, alpha=.9)
            row_axes[0].set_xlabel(f"{title} · {row['kaynak']}", fontsize=9)
            row_axes[0].text(.01, .005, f"{title} · {row['kaynak']}", transform=row_axes[0].transAxes,
                             color="white", fontsize=8, bbox={"fc": "black", "alpha": .7, "pad": 1})
        fig.savefig(ROOT / f"{model}_ornekler.png", dpi=210, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibrate-only", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    rows = all_rows()
    start = perf_counter()
    calibration = ROOT / "calibration.json"
    if calibration.exists():
        parameters = Parameters(**json.loads(calibration.read_text(encoding="utf-8"))["parametreler"])
    else:
        parameters = calibrate(rows)
    if args.calibrate_only:
        return
    val = [row for row in rows if row["bolum"] == "val"]
    assert len(val) == 826 and len({r["kaynak"] for r in val}) == 118
    prediction_file = ROOT / "validation_predictions.json"
    if prediction_file.exists():
        predictions = json.loads(prediction_file.read_text(encoding="utf-8"))
    else:
        predictions = prediction_boxes(val)
        write_json(prediction_file, predictions)
    groups = {}
    for row in val:
        groups.setdefault(row["kaynak"], []).append(row)
    jobs = [(group, {model: {r["goruntu"]: boxes[r["goruntu"]] for r in group}
                     for model, boxes in predictions.items()}, parameters) for group in groups.values()]
    records, audits = [], []
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        for index, (outcomes, details) in enumerate(pool.map(source_job, jobs), 1):
            records.extend(outcomes)
            audits.extend(details)
            if index % 10 == 0:
                print(f"{index}/{len(jobs)} doğrulama kaynağı ölçüldü", flush=True)
    assert len(records) == len(audits) == 2 * len(val)
    summary = {
        model: summarize([r for r in records if r["model"] == model],
                         [r for r in audits if r["model"] == model])
        for model in MODELS
    }
    write_csv(ROOT / "metrics.csv", records, list(records[0]))
    write_json(ROOT / "decisions.json", audits)
    write_json(ROOT / "summary.json", {"parametreler": asdict(parameters), "saniye": perf_counter()-start, **summary})
    visual_examples(val, records, audits, predictions, parameters)
    print(f"826 doğrulama parçası × 2 model tamamlandı · {ROOT}", flush=True)


if __name__ == "__main__":
    main()
