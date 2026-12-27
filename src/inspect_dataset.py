"""FIVES arşivinden çıkarılan görüntüleri ve damar maskelerini denetler."""

import argparse
import json
from collections import Counter
from io import BytesIO
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_COUNTS = {"train": 600, "test": 200}
EXPECTED_SIZE = (2048, 2048)


def read_png(path):
    # Baytlar üzerinden okuma Windows'ta Türkçe karakterli yolları da destekler.
    content = path.read_bytes()
    with Image.open(BytesIO(content)) as png:
        if png.format != "PNG":
            raise ValueError("Dosya içeriği PNG biçiminde değil.")
        mode = png.mode
        png.verify()
    pixels = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if pixels is None or pixels.size == 0:
        raise ValueError("OpenCV piksel verisini okuyamadı.")
    return pixels, mode


def mask_plane(pixels):
    # Tek kanal ya da RGB kanallarında aynı değerin tekrarlandığı maskeleri kabul et.
    if pixels.ndim == 2:
        return pixels
    if pixels.shape[2] not in (3, 4):
        raise ValueError("Beklenmeyen maske kanal sayısı.")
    blue, green, red, *alpha = cv2.split(pixels)
    if not (np.array_equal(blue, green) and np.array_equal(blue, red)):
        raise ValueError("Maskenin renk kanalları farklı değerler içeriyor.")
    if alpha and not np.all(alpha[0] == np.iinfo(pixels.dtype).max):
        raise ValueError("Maskenin alfa kanalı tam opak değil.")
    return blue


def pixel_counts(mask):
    # 8 bit maskelerde histogram, her pikseli sıralamadan sayım yapar.
    if mask.dtype == np.uint8:
        counts = cv2.calcHist([mask], [0], None, [256], [0, 256]).ravel()
        return {int(value): int(counts[value]) for value in np.flatnonzero(counts)}
    values, counts = np.unique(mask, return_counts=True)
    return {int(value): int(count) for value, count in zip(values, counts)}


def png_paths(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"Beklenen klasör bulunamadı: {folder}")
    return {
        path.name: path
        for path in sorted(folder.iterdir())
        if path.is_file() and path.suffix.lower() == ".png"
    }


def inspect_split(root, split):
    originals = png_paths(root / split / "Original")
    masks = png_paths(root / split / "Ground truth")
    pairs = sorted(originals.keys() & masks.keys())
    report = {
        "beklenen_cift_sayisi": EXPECTED_COUNTS[split],
        "goruntu_sayisi": len(originals),
        "maske_sayisi": len(masks),
        "eslesen_cift_sayisi": len(pairs),
        "maskesi_eksik_goruntuler": sorted(originals.keys() - masks.keys()),
        "goruntusu_eksik_maskeler": sorted(masks.keys() - originals.keys()),
        "okunamayan_dosyalar": [],
        "beklenmeyen_boyutlar": [],
        "boyutu_uyusmayan_ciftler": [],
        "maske_sorunlari": [],
        "bos_maskeler": [],
    }
    sizes = {"Original": {}, "Ground Truth": {}}
    dimensions = {"Original": Counter(), "Ground Truth": Counter()}
    modes = {"Original": Counter(), "Ground Truth": Counter()}
    mask_values = Counter()
    per_value_file_counts = Counter()
    unsuitable = set()
    for folder, paths in (("Original", originals), ("Ground Truth", masks)):
        for name, path in paths.items():
            relative = path.relative_to(root).as_posix()
            try:
                pixels, mode = read_png(path)
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, cv2.error) as error:
                report["okunamayan_dosyalar"].append({"dosya": relative, "hata": str(error)})
                unsuitable.add(name)
                continue

            height, width = pixels.shape[:2]
            sizes[folder][name] = (width, height)
            dimensions[folder][f"{width}x{height}"] += 1
            modes[folder][mode] += 1
            if (width, height) != EXPECTED_SIZE:
                report["beklenmeyen_boyutlar"].append(
                    {"dosya": relative, "genislik": width, "yukseklik": height}
                )
                unsuitable.add(name)
            if folder == "Ground Truth":
                try:
                    counts = pixel_counts(mask_plane(pixels))
                except ValueError as error:
                    report["maske_sorunlari"].append({"dosya": relative, "hata": str(error)})
                    unsuitable.add(name)
                    continue
                mask_values.update(counts)
                per_value_file_counts.update(counts.keys())
                if set(counts) == {0}:
                    report["bos_maskeler"].append(relative)
                if not (counts.keys() <= {0, 255} or counts.keys() <= {0, 1}):
                    report["maske_sorunlari"].append(
                        {"dosya": relative, "piksel_degerleri": sorted(counts)}
                    )
                    unsuitable.add(name)

    readable_pairs = sizes["Original"].keys() & sizes["Ground Truth"].keys()
    for name in sorted(readable_pairs):
        if sizes["Original"][name] != sizes["Ground Truth"][name]:
            report["boyutu_uyusmayan_ciftler"].append(name)
            unsuitable.add(name)

    report["okunabilen_cift_sayisi"] = len(readable_pairs)
    report["boyut_dagilimi"] = dimensions
    report["png_renk_modlari"] = modes
    report["maske_piksel_sayilari"] = dict(sorted(mask_values.items()))
    report["degeri_iceren_maske_sayilari"] = dict(sorted(per_value_file_counts.items()))
    # FIVES dosya adları sayısal kimlikle başladığından 9, 10'dan önce gelir.
    usable = sorted(
        (name for name in pairs if name not in unsuitable),
        key=lambda name: (len(name.partition("_")[0]), name),
    )
    return report, [(originals[name], masks[name]) for name in usable]


def save_example(original_path, mask_path, output):
    with Image.open(original_path) as original:
        rgb = np.asarray(original.convert("RGB"))
    mask, _ = read_png(mask_path)
    vessels = mask_plane(mask) > 0
    overlay = rgb.copy()
    # Camgöbeği katman yalnızca referans maskede işaretli damarları renklendirir.
    overlay[vessels] = np.rint(0.35 * rgb[vessels] + 0.65 * np.array([0, 255, 235]))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.7), layout="constrained")
    fig.suptitle(f"FIVES · Eğitim örneği · {original_path.name}", fontsize=19)
    axes[0].imshow(rgb)
    axes[1].imshow(vessels, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[2].imshow(overlay)
    for ax, title in zip(axes, ("Orijinal retina", "Referans damar maskesi", "Maske bindirmesi")):
        ax.set_title(title, fontsize=14, pad=10)
        ax.set_axis_off()
    destination = output / f"train_{original_path.stem}.png"
    fig.savefig(destination, dpi=170, facecolor="white")
    plt.close(fig)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw" / "fives")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs" / "dataset_inspection")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    report = {}
    has_problems = False
    for split in EXPECTED_COUNTS:
        print(f"{split} bölümü taranıyor...", flush=True)
        split_report, pairs = inspect_split(args.data_dir, split)
        report[split] = split_report
        print(
            f"{split}: {split_report['goruntu_sayisi']} görüntü, "
            f"{split_report['maske_sayisi']} maske, "
            f"{split_report['eslesen_cift_sayisi']} eşleşme.",
            flush=True,
        )
        problem_fields = (
            "maskesi_eksik_goruntuler", "goruntusu_eksik_maskeler", "okunamayan_dosyalar",
            "beklenmeyen_boyutlar", "boyutu_uyusmayan_ciftler", "maske_sorunlari",
        )
        has_problems |= len(pairs) != EXPECTED_COUNTS[split] or any(
            split_report[field] for field in problem_fields
        )
        if split == "train":
            training_pairs = pairs

    # Sıralı eğitim çiftlerinden üç farklı noktayı seçerek çıktıyı tekrarlanabilir kıl.
    if len(training_pairs) >= 3:
        last = len(training_pairs) - 1
        examples = [training_pairs[index] for index in (0, last // 2, last)]
    else:
        examples = training_pairs
    report["ornek_gorseller"] = [
        save_example(original, mask, args.output_dir).name for original, mask in examples
    ]
    report["denetim_basarili"] = not has_problems
    summary = args.output_dir / "dataset_summary.json"
    summary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"İnceleme özeti kaydedildi: {summary}")
    return int(has_problems)


if __name__ == "__main__":
    raise SystemExit(main())
