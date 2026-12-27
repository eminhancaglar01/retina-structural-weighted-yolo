"""Pilot yöntemini kayıtlı FIVES kaynak ayrımıyla tam veri setine uygular."""

import json
import os
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from analyze_topology import TRAIN_DIR
from generate_gaps import SEED, write_csv, write_json
from inspect_dataset import PROJECT_ROOT, png_paths
from prepare_yolo_gap_pilot import (
    EMPTY, SIZE, plot_labels, prepare_source, sha256, snapshot, validate_dataset,
)


OUTPUT = PROJECT_ROOT / "data" / "processed" / "yolo_gap_full"
FIVES = "10.6084/m9.figshare.19688169.v1"


def generate(job):
    import cv2

    cv2.setNumThreads(1)
    root, subset, index, source, photo, mask, rng = job
    failures = []
    rows, searches = prepare_source(
        root, subset, index, source, {source: photo}, {source: mask},
        np.random.default_rng(rng), failures, allow_missing=True,
    )
    return rows, searches, failures


def main():
    start = perf_counter()
    if OUTPUT.exists():
        raise FileExistsError(f"Mevcut veri seti korunuyor: {OUTPUT}")
    split_path = PROJECT_ROOT / "config" / "source_split.json"
    previous = json.loads(split_path.read_text(encoding="utf-8"))
    partitions = {key: previous[key] for key in ("train", "val")}
    photos, masks = (png_paths(TRAIN_DIR / folder) for folder in ("Original", "Ground truth"))
    train, val = map(set, partitions.values())
    assert len(partitions["train"]) == len(train) == 480 and len(partitions["val"]) == len(val) == 118
    assert train.isdisjoint(val) and train | val == photos.keys() - EMPTY and photos.keys() == masks.keys()
    hashes = snapshot(photos, masks)
    assert {hashes[name]["foto"] for name in train}.isdisjoint(hashes[name]["foto"] for name in val)
    with TemporaryDirectory(prefix="fives-gap-full-", dir=OUTPUT.parent) as temp:
        root = Path(temp) / OUTPUT.name
        for subset in partitions:
            for folder in ("images", "labels"):
                (root / folder / subset).mkdir(parents=True)
        shutil.copyfile(split_path, root / "source_split.json")
        shutil.copyfile(PROJECT_ROOT / "config" / "data.yaml", root / "data.yaml")
        jobs = [(root, subset, index, name, photos[name], masks[name], child)
                for child, (subset, index, name) in zip(
                    np.random.SeedSequence(SEED).spawn(len(train | val)),
                    ((key, i, name) for key, names in partitions.items() for i, name in enumerate(names)),
                    strict=True,
                )]
        t = perf_counter()
        rows, scans, rejected = [], [], []
        with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
            for index, (records, searches, failures) in enumerate(pool.map(generate, jobs), 1):
                rows.extend(records)
                scans.extend(searches)
                rejected.extend(failures)
                if index % 25 == 0 or index == len(jobs):
                    print(f"{index}/{len(jobs)} kaynak · {len(rows)} parça · {perf_counter()-t:.1f} s", flush=True)
        generation = perf_counter() - t
        assert sha256(split_path) == sha256(root / "source_split.json")
        positives = [row for row in rows if row["kutu_xyxy"] is not None]
        fields = sorted({key for row in rows for key in row if key != "baglanti"})
        scores = list(positives[0]["baglanti"])
        write_json(root / "annotations.json", rows)
        write_csv(root / "annotations.csv", [
            {**{k: row.get(k) for k in fields}, **{k: s["oran"] for k, s in row.get("baglanti", {}).items()}}
            for row in rows
        ], [*fields, *scores])
        write_json(root / "invalid_attempts.json", rejected)
        write_json(root / "source_searches.json", scans)
        validation_start = perf_counter()
        version = validate_dataset(root, rows, partitions, hashes, photos, masks)
        assert snapshot(photos, masks) == hashes
        plot_labels(root, rows, photos)
        diameters = np.array([row["cap_piksel"] for row in positives])
        weights = np.array([row["w"] for row in positives])
        hashes_after = {
            subset: {sha256(root / row["goruntu"]) for row in rows if row["bolum"] == subset}
            for subset in partitions
        }
        assert hashes_after["train"].isdisjoint(hashes_after["val"])
        assert {r["kaynak"] for r in rows} == train | val
        assert not any(root.glob("labels/*.cache"))
        report = {
            "fives_doi": FIVES, "ultralytics": version, "seed": SEED, "boyut": SIZE,
            "ayrim_sha256": sha256(split_path), "etiket_manifest_sha256": sha256(root / "annotations.json"),
            "uretim_saniye": generation, "dogrulama_saniye": perf_counter() - validation_start,
            "toplam_saniye": perf_counter() - start, "saglama_toplami_dogrulanan_ham_dosya": len(hashes) * 2,
            "kaynak_sayisi": dict(map(lambda kv: (kv[0], len(kv[1])), partitions.items())),
            "parca_sayisi": {key: dict(Counter(row.get("tur", "negatif") for row in rows if row["bolum"] == key))
                            for key in partitions},
            "gecersiz_deneme": len(rejected), "ret_nedenleri": dict(Counter(r["neden"] for r in rejected)),
            "eksik_konumlar": [scan for scan in scans if not scan["secildi"]],
            "cap_kantilleri_min_q1_medyan_q3_maks": np.quantile(diameters, [0, .25, .5, .75, 1]).tolist(),
            "cap_dagilimi": {"7_12": int((diameters < 12).sum()), "12_19": int(((diameters >= 12) & (diameters < 19)).sum()),
                            "19_28": int((diameters >= 19).sum())},
            "agirlik_min_medyan_maks": np.quantile(weights, [0, .5, 1]).tolist(),
            "aday_etiket_politikasi": "Pilot eşikleri ve aynı konumda üç boyutta doğrulama korunmuştur.",
        }
        write_json(root / "full_report.json", report)
        shutil.move(root, OUTPUT)
    print(f"DOĞRULANDI · {len(rows)} görüntü · {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
