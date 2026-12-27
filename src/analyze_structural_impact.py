"""Doğrulanmış damar kopukluklarında global ve yerel bağlantı kaybını ölçer."""

import json
from collections import Counter
from fractions import Fraction

import cv2
import numpy as np

from analyze_topology import ANATOMY_NOTE, SAMPLES, analyze_mask
from generate_gaps import OUTPUT as GAP_DIR
from generate_gaps import SCALES, TYPES, write_csv, write_json
from inspect_dataset import PROJECT_ROOT, mask_plane, read_png

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


OUTPUT = PROJECT_ROOT / "runs" / "structural_impact"
RADII = (64, 128, 256)
PAIR_KEYS = ("global", *(f"yerel_{radius}" for radius in RADII))
BRANCH_KEYS = tuple(f"dallanma_{radius}" for radius in RADII)
KEYS = (*PAIR_KEYS, *BRANCH_KEYS)
SIZE_NAMES = ("Küçük", "Orta", "Büyük")
TYPE_NAMES = ("Normal damar", "Dallanma yakını")
LABELS = dict(zip(KEYS, ("Global", "Yerel 64", "Yerel 128", "Yerel 256",
                         "Dallanma 64", "Dallanma 128", "Dallanma 256"), strict=True))


def choose_two(counts):
    return int(np.sum(counts * (counts - 1) // 2, dtype=np.int64))


def ratio(possible, retained, missing_reason):
    lost = possible - retained
    return {
        "oran": lost / possible if possible else None,
        "kayip": lost,
        "payda": possible,
        "durum": "olculebilir" if possible else missing_reason,
    }


def pair_loss(ref_labels, cut_labels):
    # Referans bileşeni ve (referans, bozulmuş) bileşen kesişimi için C(n, 2).
    _, original_counts = np.unique(ref_labels, return_counts=True)
    _, retained_counts = np.unique(
        np.column_stack((ref_labels, cut_labels)), axis=0, return_counts=True,
    )
    return ratio(choose_two(original_counts), choose_two(retained_counts), "uygun_cift_yok")


def branch_loss(ref_labels, cut_labels, branch_ref, branch_cut, reference_branch_count):
    if not reference_branch_count:
        return ratio(0, 0, "referans_dallanma_adayi_yok")
    if not len(branch_ref):
        return ratio(0, 0, "korunan_dallanma_temsilcisi_yok")
    original_counts = Counter(ref_labels)
    retained_counts = Counter(zip(ref_labels, cut_labels, strict=True))
    # Her dallanma bölgesi bir kez temsil edilir; temsilcinin kendisi paydadan çıkar.
    possible = sum(original_counts[r] - 1 for r in branch_ref)
    retained = sum(retained_counts[r, c] - 1 for r, c in zip(branch_ref, branch_cut, strict=True))
    return ratio(possible, retained, "uygun_dallanma_nokta_iliskisi_yok")


def component_labels(mask):
    return cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[1]


def within_radius(yx, center, radius):
    return np.sum((yx - center) ** 2, axis=1) <= radius**2


def impact(reference, damaged, skeleton, junctions, center_xy, reference_labels):
    if reference.shape != damaged.shape or np.any(damaged & ~reference):
        raise ValueError("Bozulmuş maske referansla aynı boyutta ve onun alt kümesi olmalı.")
    cut_labels = component_labels(damaged)
    # Aynı referans iskeleti her iki maskede sorgulanır. Etiketler kırpma öncesi hesaplanır.
    points = np.argwhere(skeleton & damaged)
    rows, cols = points.T
    ref, cut = reference_labels[rows, cols], cut_labels[rows, cols]
    center_yx = np.asarray(center_xy[::-1], dtype=np.int64)
    results = {"global": pair_loss(ref, cut)}
    for radius in RADII:
        points_in_disk = within_radius(points, center_yx, radius)
        results[f"yerel_{radius}"] = pair_loss(ref[points_in_disk], cut[points_in_disk])
        nearby = junctions[within_radius(junctions, center_yx, radius)]
        branch_rows, branch_cols = nearby.T
        survives = damaged[branch_rows, branch_cols]
        branch_rows, branch_cols = branch_rows[survives], branch_cols[survives]
        branch = branch_loss(
            ref[points_in_disk], cut[points_in_disk],
            reference_labels[branch_rows, branch_cols], cut_labels[branch_rows, branch_cols],
            len(nearby),
        )
        branch["referans_aday_sayisi"] = len(nearby)
        branch["korunan_aday_sayisi"] = int(survives.sum())
        results[f"dallanma_{radius}"] = branch
    return results


def read_mask(relative):
    pixels, _ = read_png(GAP_DIR / relative)
    return mask_plane(pixels) > 0


def flatten(records):
    for record in records:
        row = {key: value for key, value in record.items() if key != "baglanti"}
        for metric, measurement in record["baglanti"].items():
            row.update({f"{metric}_{key}": value for key, value in measurement.items()})
        yield row


def exact_value(measurement):
    if measurement["payda"]:
        return Fraction(measurement["kayip"], measurement["payda"])
    return None


def compare_pairs(records, prior_pairs):
    index = {(r["dosya"], r["boyut"], r["tur"]): r for r in records}
    comparisons = []
    counts = {metric: Counter() for metric in KEYS}
    for pair in prior_pairs:
        name, size = pair["dosya"], pair["boyut"]
        normal, branch = (index[name, size, kind] for kind in TYPES)
        if (normal["silinen_piksel"], branch["silinen_piksel"]) != (
            pair["normal_silinen"], pair["dallanma_yakini_silinen"]
        ):
            raise ValueError(f"Silinen piksel sayısı eşleştirme kaydıyla uyuşmuyor: {name} {size}")
        row = {**pair}
        for metric in KEYS:
            a, b = (exact_value(record["baglanti"][metric]) for record in (normal, branch))
            difference = None if a is None or b is None else b - a
            if difference is None:
                result = "olculemedi"
            elif difference > 0:
                result = "dallanma_yakini_yuksek"
            elif difference < 0:
                result = "normal_yuksek"
            else:
                result = "esit"
            counts[metric][result] += 1
            row[f"{metric}_normal"] = float(a) if a is not None else None
            row[f"{metric}_dallanma_yakini"] = float(b) if b is not None else None
            row[f"{metric}_fark"] = float(difference) if difference is not None else None
            row[f"{metric}_yon"] = result
        comparisons.append(row)
    return comparisons, counts


def trend(values):
    if any(value is None for value in values):
        return "eksik_olcum"
    first, second, third = values
    if first == second == third:
        return "sabit"
    if first <= second <= third:
        return "azalmayan"
    if first >= second >= third:
        return "artmayan"
    return "yon_degistiren"


def sensitivity(records):
    index = {(r["dosya"], r["tur"], r["boyut"]): r["baglanti"] for r in records}
    by_size = {metric: Counter(
        trend([exact_value(index[name, kind, size][metric]) for size in SCALES])
        for name in SAMPLES for kind in TYPES
    ) for metric in KEYS}
    by_radius = {}
    for label, metrics in (("yerel", PAIR_KEYS[1:]), ("dallanma", BRANCH_KEYS)):
        by_radius[label] = Counter(
            trend([exact_value(record["baglanti"][metric]) for metric in metrics])
            for record in records
        )
    return {"boyuta_gore": by_size, "yaricapa_gore": by_radius}


def plot_comparisons(pairs):
    # İşaretli farklar yüzde puandır; boş hücreler geçerli iki ölçüm bulunmadığını gösterir.
    values = np.array([[row[f"{key}_fark"] for row in pairs] for key in KEYS], dtype=float) * 100
    finite = values[np.isfinite(values)]
    bound = max(1, np.abs(finite).max()) if finite.size else 1
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#e5e7eb")
    fig, ax = plt.subplots(figsize=(13, 5.1), layout="constrained")
    view = ax.imshow(values, cmap=cmap, vmin=-bound, vmax=bound, aspect="auto")
    fig.suptitle("Eşleşen kopukluklarda bağlantı kaybı farkı", fontsize=17)
    ax.set_title("Dallanma yakını eksi normal damar · yüzde puan", fontsize=11, pad=11)
    ax.set_xticks(range(len(pairs)), [
        f"{row['dosya'].removesuffix('.png')}\n{dict(zip(SCALES, SIZE_NAMES))[row['boyut']]}"
        for row in pairs
    ])
    ax.set_yticks(range(len(KEYS)), [LABELS[key] for key in KEYS])
    for y, x in np.ndindex(values.shape):
        value = values[y, x]
        annotation = f"{value:+.2f}".replace(".", ",") if np.isfinite(value) else "—"
        if value == 0:
            annotation = "0,00"
        ax.text(x, y, annotation, ha="center", va="center", fontsize=9,
                color="white" if abs(value) > bound * 0.62 else "#111827")
    for x in (2.5, 5.5):
        ax.axvline(x, color="white", lw=2)
    fig.colorbar(view, ax=ax, fraction=0.029, pad=0.018, label="Fark (yüzde puan)")
    fig.savefig(OUTPUT / "eslesmis_farklar.png", dpi=220, facecolor="white")
    plt.close(fig)


def plot_sensitivity(records):
    index = {(r["dosya"], r["tur"], r["boyut"]): r for r in records}
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), layout="constrained")
    fig.suptitle("Bağlantı kaybının kopukluk boyutuna ve yarıçapa duyarlılığı", fontsize=16)
    colors = ("#007a78", "#913a8a", "#a7520b")
    for ax, metric in zip(axes.flat, KEYS):
        for name, color in zip(SAMPLES, colors, strict=True):
            for kind, type_name, line in zip(TYPES, TYPE_NAMES, ("-", "--"), strict=True):
                values = [index[name, kind, size]["baglanti"][metric]["oran"] for size in SCALES]
                ax.plot(range(3), np.array(values, dtype=float), linestyle=line, color=color,
                        marker="o", markersize=4, label=f"{name.removesuffix('.png')} · {type_name}")
        ax.set_title(LABELS[metric])
        ax.set_xticks(range(3), SIZE_NAMES)
        ax.set_ylim(-0.025, 1.025)
        ax.set_yticks((0, 0.25, 0.5, 0.75, 1))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 3].axis("off")
    axes[1, 3].legend(handles, labels, loc="center", frameon=False, title="FIVES eğitim örnekleri")
    fig.savefig(OUTPUT / "boyut_ve_yaricap.png", dpi=220, facecolor="white")
    plt.close(fig)


def main():
    previous = json.loads((GAP_DIR / "gap_summary.json").read_text(encoding="utf-8"))
    records, references = [], {}
    expected = {(name, size, kind) for name in SAMPLES for size in SCALES for kind in TYPES}
    source_rows = previous["sonuclar"]
    actual = {(r["dosya"], r["boyut"], r["tur"]) for r in source_rows}
    if actual != expected or len(source_rows) != len(expected):
        raise ValueError("Beklenen 18 benzersiz eğitim örneği bulunamadı.")
    pairs = previous["karsilastirmalar"]
    if len(pairs) != 9 or {(r["dosya"], r["boyut"]) for r in pairs} != {
        (name, size) for name in SAMPLES for size in SCALES
    }:
        raise ValueError("Beklenen dokuz eşleşme bulunamadı.")

    for row in source_rows:
        path = row["referans_maske"]
        if path not in references:
            reference = read_mask(path)
            skeleton, _, junctions, _ = analyze_mask(reference)
            references[path] = (reference, skeleton, junctions, component_labels(reference))
        reference, skeleton, junctions, labels = references[path]
        damaged = read_mask(row["bozulmus_maske"])
        scores = impact(reference, damaged, skeleton, junctions, row["merkez_xy"], labels)
        if int((reference & ~damaged).sum()) != row["silinen_piksel"]:
            raise ValueError(f"Silinen piksel sayısı manifestle uyuşmuyor: {row['bozulmus_maske']}")
        records.append({**row, "baglanti": scores})

    comparisons, counts = compare_pairs(records, pairs)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = list(flatten(records))
    write_csv(OUTPUT / "structural_impact.csv", rows, list(rows[0]))
    write_csv(OUTPUT / "paired_comparisons.csv", comparisons, list(comparisons[0]))
    write_json(OUTPUT / "structural_impact.json", {
        "yaricaplar_piksel": RADII,
        "komsuluk": 8,
        "cift_olcutu": "1 - sum_ij C(n_ij, 2) / sum_i C(n_i, 2). "
                      "n_i, referans bileşenindeki silinmemiş iskelet noktası sayısıdır. "
                      "n_ij, bu noktaların bozulmuş j bileşeninde kalan sayısıdır.",
        "yerel_secim": "Kesi merkezine Öklid uzaklığı en çok R olan referans iskelet noktaları. "
                       "Bileşen etiketleri tam maskelerden hesaplanır.",
        "dallanma_olcutu": "Aynı diskteki korunmuş aday temsilcilerinden korunmuş iskelet "
                           "noktalarına olan ilişkilerde 1 - sum_b(n_ij(b)-1) / sum_b(n_i(b)-1). "
                           "Her b kendi bileşen çiftini kullanır; kendisi hariçtir.",
        "not": ANATOMY_NOTE,
        "eslesme_yon_sayilari": counts,
        "duyarlilik": sensitivity(records),
        "sonuclar": records,
        "eslesmeler": comparisons,
    })
    plot_comparisons(comparisons)
    plot_sensitivity(records)
    print(f"{len(records)} kopukluk, {len(comparisons)} eşleşme · {OUTPUT}")


if __name__ == "__main__":
    main()
