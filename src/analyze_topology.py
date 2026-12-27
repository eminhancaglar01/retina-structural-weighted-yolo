"""Üç FIVES eğitim örneğinin damar iskeletini ve 8-komşuluk yapısını inceler."""

import csv
import json

import numpy as np
from PIL import Image
from scipy.ndimage import convolve, maximum_filter
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize

from inspect_dataset import PROJECT_ROOT, mask_plane, read_png

# İnceleme betiği çizim için Matplotlib'in Agg arka ucunu ayarlar.
import matplotlib.pyplot as plt


TRAIN_DIR = PROJECT_ROOT / "data" / "raw" / "fives" / "train"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "topology_analysis"
SAMPLES = ("1_A.png", "300_D.png", "600_N.png")
CSV_FIELDS = (
    "dosya",
    "damar_pikseli",
    "iskelet_pikseli",
    "uc_noktasi",
    "dallanma_bolgesi_adayi",
    "baglantili_bilesen",
)
ANATOMY_NOTE = (
    "İki boyutlu damar kesişimleri bu yöntemle gerçek anatomik "
    "dallanmalardan kesin olarak ayırt edilemez."
)


def analyze_mask(mask):
    skeleton = skeletonize(mask, method="zhang")

    # Merkez hariç sekiz komşuyu say. Görüntünün dışı arka plan kabul edilir.
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    degree = convolve(skeleton.astype(np.uint8), kernel, mode="constant", cval=0)
    endpoints = np.argwhere(skeleton & (degree == 1))
    candidates = skeleton & (degree >= 3)

    # Bitişik adaylar tek bölgedir. Her bölgeyi merkezine en yakın aday pikseli gösterir.
    candidate_labels = label(candidates, connectivity=2)
    representatives = []
    for region in regionprops(candidate_labels):
        coords = region.coords
        distance_squared = ((coords - region.centroid) ** 2).sum(axis=1)
        representatives.append(coords[distance_squared.argmin()])
    junctions = np.asarray(representatives, dtype=np.intp).reshape(-1, 2)
    _, components = label(skeleton, connectivity=2, return_num=True)

    return skeleton, endpoints, junctions, components


def save_figure(photo, mask, skeleton, endpoints, junctions, name, output):
    # Tek piksellik iskeleti yalnızca çizim için belirginleştir.
    visible_skeleton = maximum_filter(skeleton, size=3, mode="constant", cval=0)
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.5), layout="constrained")
    fig.suptitle(f"FIVES · Damar iskeleti analizi · {name}", fontsize=19)
    for ax, panel, title in zip(
        axes,
        (photo, mask, visible_skeleton, visible_skeleton),
        ("Orijinal retina", "Referans damar maskesi", "Damar iskeleti", "İşaretli iskelet"),
    ):
        ax.imshow(panel, cmap="gray", vmin=0, vmax=1, interpolation="hanning")
        ax.set_title(title, fontsize=14, pad=9)
        ax.set_axis_off()

    marked = axes[-1]
    marked.scatter(
        endpoints[:, 1], endpoints[:, 0], s=14, c="#ff4343", marker="o",
        edgecolors="black", linewidths=0.35, label="Uç noktası",
    )
    marked.scatter(
        junctions[:, 1], junctions[:, 0], s=19, facecolors="none", marker="D",
        edgecolors="#30df70", linewidths=0.9, label="Dallanma bölgesi adayı",
    )
    marked.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.018), ncol=2, fontsize=9,
        markerscale=1.15, frameon=False, handletextpad=0.4, columnspacing=1.1,
    )
    fig.savefig(output, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    measurements = []
    skipped = []
    for name in SAMPLES:
        mask_pixels, _ = read_png(TRAIN_DIR / "Ground truth" / name)
        mask = mask_plane(mask_pixels) > 0
        # Damar pikseli olmayan maskeler için ölçüm ve görsel üretme.
        if not mask.any():
            skipped.append(name)
            print(f"Boş maske atlandı: {name}")
            continue

        with Image.open(TRAIN_DIR / "Original" / name) as image:
            photo = np.asarray(image.convert("RGB"))
        if photo.shape[:2] != mask.shape:
            raise ValueError(f"Görüntü ve maske boyutları farklı: {name}")

        skeleton, endpoints, junctions, components = analyze_mask(mask)
        figure = f"{name.removesuffix('.png')}_topology.png"
        save_figure(photo, mask, skeleton, endpoints, junctions, name, OUTPUT_DIR / figure)
        measurements.append({
            "dosya": name,
            "damar_pikseli": int(np.count_nonzero(mask)),
            "iskelet_pikseli": int(np.count_nonzero(skeleton)),
            "uc_noktasi": len(endpoints),
            "dallanma_bolgesi_adayi": len(junctions),
            "baglantili_bilesen": int(components),
            # NumPy satır-sütun sırasını görselde kullanılan x-y sırasına çevir.
            "uc_noktalari_xy": endpoints[:, ::-1].tolist(),
            "dallanma_bolgesi_temsilcileri_xy": junctions[:, ::-1].tolist(),
            "gorsel": figure,
        })
        print(f"İncelendi: {name}")

    # UTF-8 BOM, CSV'nin Windows'ta Excel ile Türkçe karakterleri koruyarak açılmasını sağlar.
    with (OUTPUT_DIR / "topology_summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(measurements)
    report = {
        "iskelet_yontemi": "scikit-image skeletonize (Zhang)",
        "komsuluk": 8,
        "uc_noktasi_kurali": "İskelette tam bir komşusu olan piksel.",
        "dallanma_bolgesi_kurali": "En az üç komşusu olan iskelet piksellerinin 8-bağlantılı grubu.",
        "baglantili_bilesen_kurali": "İskelet üzerinde 8-bağlantılı bileşen; izole pikseller dahil.",
        "koordinatlar": "[x, y], sıfır tabanlı; başlangıç görüntünün sol üst köşesi.",
        "gorsellestirme": "İskelet çizgileri yalnızca PNG gösteriminde kalınlaştırılmıştır.",
        "not": ANATOMY_NOTE,
        "atlanan_bos_maskeler": skipped,
        "sonuclar": measurements,
    }
    (OUTPUT_DIR / "topology_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Sonuç klasörü: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
