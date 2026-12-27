"""Sabit iskelet noktalarıyla aday yapısal önem puanını hesaplar."""

import json
from collections import defaultdict

import numpy as np

from analyze_structural_impact import (
    BRANCH_KEYS, PAIR_KEYS, RADII, branch_loss, component_labels, impact, pair_loss,
    read_mask, within_radius,
)
from analyze_topology import analyze_mask
from generate_gaps import OUTPUT as GAP_DIR
from generate_gaps import SCALES, write_csv, write_json
from inspect_dataset import PROJECT_ROOT


OUTPUT = PROJECT_ROOT / "runs" / "structural_weight"


def fixed_impact(reference, damaged, skeleton, junctions, center_xy, labels, exclusion):
    # Damar silinmeleri en büyük planlanan kesinin içinde kalmalıdır.
    if np.any(damaged & ~reference) or np.any(reference & ~damaged & ~exclusion):
        raise ValueError("Maske değişikliği en büyük planlanan kesinin dışına taşıyor.")
    points = np.argwhere(skeleton & ~exclusion)
    after = component_labels(damaged)
    ref_labels, cut_labels = labels[tuple(points.T)], after[tuple(points.T)]
    scores = {"global": pair_loss(ref_labels, cut_labels)}
    center = np.asarray(center_xy[::-1], dtype=np.int64)
    for radius in RADII:
        inside = within_radius(points, center, radius)
        scores[f"yerel_{radius}"] = pair_loss(ref_labels[inside], cut_labels[inside])
        nearby = junctions[within_radius(junctions, center, radius)]
        available = nearby[~exclusion[tuple(nearby.T)]]
        coords = tuple(available.T)
        branch = branch_loss(
            ref_labels[inside], cut_labels[inside], labels[coords], after[coords], len(nearby),
        )
        if len(nearby) and not len(available):
            branch["durum"] = "dallanma_temsilcileri_sabit_kume_disinda"
        branch["referans_aday_sayisi"] = len(nearby)
        branch["sabit_kumede_aday_sayisi"] = len(available)
        scores[f"dallanma_{radius}"] = branch
    return scores


def structural_weight(scores):
    values = [scores[key]["oran"] for key in PAIR_KEYS]
    if any(value is None for value in values):
        return None, None
    if not all(0 <= value <= 1 for value in values):
        raise ValueError("Bağlantı kaybı 0–1 aralığı dışında.")
    importance = sum(values) / len(PAIR_KEYS)
    weight = 1 + 2 * importance
    if not 1 <= weight <= 3:
        raise ValueError("Aday ağırlık 1–3 aralığı dışında.")
    return importance, weight


def main():
    previous = json.loads((GAP_DIR / "gap_summary.json").read_text(encoding="utf-8"))
    grouped = defaultdict(list)
    for record in previous["sonuclar"]:
        grouped[record["dosya"], record["tur"], tuple(record["merkez_xy"])].append(record)
    rows, details = [], []
    for (name, kind, center), group in grouped.items():
        if {r["boyut"] for r in group} != set(SCALES) or len(group) != len(SCALES):
            raise ValueError(f"Eksik veya yinelenmiş kesi boyutu: {name} {kind}")
        reference = read_mask(group[0]["referans_maske"])
        skeleton, _, junctions, _ = analyze_mask(reference)
        labels = component_labels(reference)
        masks = {record["boyut"]: read_mask(record["bozulmus_maske"]) for record in group}
        # Referans iskeleti damar içinde olduğundan büyük kesinin silinen bölgesi,
        # planlanan dikdörtgenin iskelet üzerindeki etkisini tam olarak temsil eder.
        exclusion = reference & ~masks["buyuk"]
        for size in SCALES:
            damaged = masks[size]
            old = impact(reference, damaged, skeleton, junctions, center, labels)
            new = fixed_impact(reference, damaged, skeleton, junctions, center, labels, exclusion)
            old_score, old_weight = structural_weight(old)
            score, weight = structural_weight(new)
            row = {"dosya": name, "tur": kind, "boyut": size, "merkez_x": center[0],
                   "merkez_y": center[1], "eski_S": old_score, "eski_w": old_weight,
                   "S": score, "w": weight}
            for key in (*PAIR_KEYS, *BRANCH_KEYS):
                a, b = old[key]["oran"], new[key]["oran"]
                row[f"eski_{key}"] = a
                row[f"yeni_{key}"] = b
                row[f"fark_{key}"] = None if a is None or b is None else b - a
                row[f"durum_{key}"] = new[key]["durum"]
            rows.append(row)
            details.append({**row, "eski_olcumler": old, "sabit_olcumler": new})
    if len(rows) != 18:
        raise ValueError(f"Beklenen 18 örnek yerine {len(rows)} örnek ölçüldü.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "weight_comparison.csv", rows, list(rows[0]))
    write_json(OUTPUT / "weight_comparison.json", {
        "formul": "S = (C64 + C128 + C256 + Cglobal) / 4; w = 1 + 2S",
        "sabit_kume": "En büyük planlanan kesinin dışında kalan referans iskelet noktaları.",
        "sonuclar": details,
    })
    print(f"{len(rows)} örneğin eski ve sabit ölçümleri yazıldı: {OUTPUT}")


if __name__ == "__main__":
    main()
