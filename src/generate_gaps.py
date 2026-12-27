"""Gerçek FIVES eğitim maskelerinde kontrollü damar kesileri oluşturur."""

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from analyze_topology import ANATOMY_NOTE, SAMPLES, TRAIN_DIR, analyze_mask
from inspect_dataset import PROJECT_ROOT, mask_plane, read_png

import matplotlib.pyplot as plt


OUTPUT = PROJECT_ROOT / "runs" / "gap_analysis"
SEED = 42
SCALES = {"kucuk": 0.6, "orta": 1.0, "buyuk": 1.5}
TYPES = ("normal", "dallanma_yakini")
METRICS = ("damar_pikseli", "iskelet_pikseli", "uc_noktasi",
           "dallanma_bolgesi_adayi", "baglantili_bilesen")
NEIGHBORS = [(y, x) for y in (-1, 0, 1) for x in (-1, 0, 1) if (y, x) != (0, 0)]
SITE_TARGET = 20
SITE_LIMIT = 220


@dataclass
class Site:
    center: tuple
    diameter: float
    tangent: np.ndarray
    anchors: tuple
    junction: tuple | None


def measurements(mask, topology):
    skeleton, endpoints, junctions, components = topology
    return dict(zip(METRICS, (int(mask.sum()), int(skeleton.sum()), len(endpoints),
                              len(junctions), int(components)), strict=True))


def follow(skeleton, degree, center, first, limit):
    # Derecesi iki olan iskelet zincirini ilk uç veya dallanma adayına kadar izle.
    path = [center, first]
    while len(path) <= limit:
        y, x = path[-1]
        if degree[y, x] != 2:
            break
        previous = path[-2]
        successor = next(
            (y + dy, x + dx) for dy, dx in NEIGHBORS
            if (y + dy, x + dx) != previous and skeleton[y + dy, x + dx]
        )
        if successor == center:
            break
        path.append(successor)
    return path


def has_three_arms(skeleton, junction, width):
    # Kısa iskelet çıkıntılarını elemek için aday çevresindeki iki çemberi geçen kolları say.
    cy, cx = junction
    outer_radius = max(12, int(np.ceil(1.35 * width)))
    inner_radius = max(5, int(np.ceil(0.5 * width)))
    radius = outer_radius + 2
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    distance_squared = y * y + x * x
    outer_disk = distance_squared <= outer_radius**2
    inner_disk = distance_squared < inner_radius**2
    local = skeleton[cy - radius:cy + radius + 1, cx - radius:cx + radius + 1]
    if local.shape != outer_disk.shape:
        return False
    _, labels = cv2.connectedComponents((local & outer_disk).astype(np.uint8), connectivity=8)
    junction_component = labels == labels[radius, radius]
    annulus = junction_component & ~inner_disk
    _, arms = cv2.connectedComponents(annulus.astype(np.uint8), connectivity=8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    inner_edge = annulus & (cv2.dilate(inner_disk.astype(np.uint8), kernel) != 0)
    outer_edge = annulus & (cv2.dilate((~outer_disk).astype(np.uint8), kernel) != 0)
    return len(np.intersect1d(arms[inner_edge], arms[outer_edge])) >= 3


def candidate_sites(skeleton, degree, diameter, junction_distance, kind, rng):
    eligible = skeleton & (degree == 2) & (diameter >= 7) & (diameter <= 28)
    if kind == "normal":
        eligible &= junction_distance >= 3.5 * diameter
    else:
        eligible &= (junction_distance >= 1.3 * diameter) & (junction_distance <= 3.4 * diameter)
    # Zincir izleme ve kesme penceresi görüntü sınırları içinde kalır.
    eligible[:100] = eligible[-100:] = False
    eligible[:, :100] = eligible[:, -100:] = False
    centers = np.argwhere(eligible)
    for index in rng.permutation(len(centers)):
        y, x = map(int, centers[index])
        width = float(diameter[y, x])
        center = (y, x)
        first_steps = [(y + dy, x + dx) for dy, dx in NEIGHBORS if skeleton[y + dy, x + dx]]
        paths = [follow(skeleton, degree, center, step, int(np.ceil(3.4 * width))) for step in first_steps]
        anchor_step = int(np.ceil(1.35 * width))
        if any(len(path) <= anchor_step for path in paths):
            continue
        junction = None
        if kind == "dallanma_yakini":
            linked = [
                (index, path[-1]) for index, path in enumerate(paths)
                if degree[path[-1]] >= 3
                and 1.3 * width <= np.linalg.norm(np.subtract(path[-1], center)) <= 3.4 * width
                and has_three_arms(skeleton, path[-1], width)
            ]
            if not linked:
                continue
            proximal, junction = min(linked, key=lambda item: len(paths[item[0]]))
            paths = [paths[proximal], paths[1 - proximal]]
        tangent_step = max(3, int(np.ceil(0.35 * width)))
        tangent = np.subtract(paths[1][tangent_step], paths[0][tangent_step]).astype(float)
        if not np.any(tangent):
            continue
        yield Site(center, width, tangent / np.linalg.norm(tangent),
                   tuple(path[anchor_step] for path in paths), junction)


def cut_window(mask, site, length):
    # Dikdörtgenin kısa ekseni damar doğrultusunda, uzun ekseni damara diktir.
    cy, cx = site.center
    radius = int(np.ceil(max(length / 2, 0.95 * site.diameter) * 1.5)) + 2
    window = np.s_[cy - radius:cy + radius + 1, cx - radius:cx + radius + 1]
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    ty, tx = site.tangent
    rectangle = (np.abs(y * ty + x * tx) <= length / 2) & (
        np.abs(-y * tx + x * ty) <= 0.95 * site.diameter
    )
    return window, mask[window] & rectangle


def validate_cut(mask, original_labels, original_count, junction_pixels, site, length):
    window, removed = cut_window(mask, site, length)
    count = int(removed.sum())
    origin = original_labels[site.center]
    if not count:
        return count, "Keside damar pikseli yok."
    if np.any(junction_pixels[window] & removed):
        return count, "Kesi bir dallanma adayı pikselini siliyor."
    if np.any(original_labels[window][removed] != origin):
        return count, "Kesi başka bir bağlantılı bileşene dokunuyor."
    if cv2.connectedComponents(removed.astype(np.uint8), connectivity=8)[0] != 2:
        return count, "Silinen pikseller tek bir 8-bağlantılı bölge oluşturmuyor."

    damaged = mask.astype(np.uint8)
    damaged[window][removed] = 0
    after_count, after_labels = cv2.connectedComponents(damaged, connectivity=8)
    first, second = (int(after_labels[anchor]) for anchor in site.anchors)
    if not first or not second:
        return count, "Kesi, doğrulama için seçilen taraflardan birini sildi."
    if first == second:
        return count, "Kesi sonrasında iki taraf hâlâ 8-bağlantılı."
    if after_count != original_count + 1:
        return count, "Etkilenen damar bileşeni tam iki parçaya ayrılmadı."
    if site.junction is not None and after_labels[site.junction] != first:
        return count, "Dallanma adayı damarın yakın tarafına bağlı kalmadı."
    return count, ""


def evaluate_sites(mask, skeleton, kind, rng, sample, rejected):
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    degree = cv2.filter2D(skeleton.astype(np.uint8), -1, kernel, borderType=cv2.BORDER_CONSTANT)
    junction_pixels = skeleton & (degree >= 3)
    diameter = 2 * cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) - 1
    junction_distance = cv2.distanceTransform(
        (~junction_pixels).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE,
    )
    original_count, original_labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    pool = []
    attempted = 0
    valid_trials = 0
    for site in candidate_sites(skeleton, degree, diameter, junction_distance, kind, rng):
        attempted += 1
        cuts = {}
        for size, factor in SCALES.items():
            length = factor * site.diameter
            count, error = validate_cut(mask, original_labels, original_count, junction_pixels, site, length)
            if error:
                rejected.append({
                    "dosya": sample, "tur": kind, "boyut": size, "x": site.center[1],
                    "y": site.center[0], "cap_piksel": round(site.diameter, 3),
                    "silinen_piksel": count, "neden": error,
                })
            else:
                valid_trials += 1
                cuts[size] = (length, count)
        if len(cuts) == len(SCALES):
            pool.append((site, cuts))
        if len(pool) >= SITE_TARGET or attempted >= SITE_LIMIT:
            break
    return pool, {"denenen_kesi": attempted * len(SCALES), "gecerli_kesi": valid_trials,
                  "uc_boyutu_gecerli_konum": len(pool)}


def pixel_difference(first, second):
    return abs(first - second) / max(first, second)


def match_sites(normal_pool, branch_pool):
    # Her türde aynı konumu üç boyutta kullan. İki türün alan farklarını birlikte küçült.
    def score(pair):
        normal, branch = pair
        differences = [pixel_difference(normal[1][size][1], branch[1][size][1]) for size in SCALES]
        return max(differences), sum(differences)

    return min(((normal, branch) for normal in normal_pool for branch in branch_pool), key=score)


def save_mask(mask, path):
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)


def save_zoom(mask, damaged, site, kind, size, count, path):
    cy, cx = site.center
    radius = max(45, int(np.ceil(3.8 * site.diameter)))
    view = np.s_[max(0, cy - radius):cy + radius + 1, max(0, cx - radius):cx + radius + 1]
    before, after = mask[view], damaged[view]
    overlay = np.repeat((before.astype(np.uint8) * 235)[..., None], 3, axis=2)
    overlay[before & ~after] = (255, 67, 67)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.3), layout="constrained")
    kind_label = "Normal damar" if kind == "normal" else "Dallanma yakını"
    size_label = {"kucuk": "Küçük", "orta": "Orta", "buyuk": "Büyük"}[size]
    fig.suptitle(f"{path.name.split('_' + kind)[0]} · {kind_label} · {size_label}", fontsize=16)
    for ax, panel, title in zip(
        axes, (before, after, overlay),
        ("Referans maske", "Kopukluk sonrası", f"Silinen bölge · {count} piksel"), strict=True,
    ):
        ax.imshow(panel, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=12)
        ax.axis("off")
    if site.junction is not None:
        jy, jx = site.junction
        axes[2].scatter(jx - view[1].start, jy - view[0].start, s=52, marker="D",
                        facecolors="none", edgecolors="#2bf08c", linewidths=1.6,
                        label="Korunan dallanma adayı")
        axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.015), frameon=False, fontsize=9)
    fig.savefig(path, dpi=240, facecolor="white")
    plt.close(fig)


def save_example(mask, base, sample, kind, site, size, length, count):
    window, removed = cut_window(mask, site, length)
    damaged = mask.copy()
    damaged[window][removed] = False
    after = measurements(damaged, analyze_mask(damaged))
    name = f"{Path(sample).stem}_{kind}_{size}.png"
    damaged_path = Path("bozulmus_maskeler") / name
    zoom_path = Path("yakin_planlar") / name
    save_mask(damaged, OUTPUT / damaged_path)
    save_zoom(mask, damaged, site, kind, size, count, OUTPUT / zoom_path)
    return {
        "dosya": sample, "tur": kind, "boyut": size,
        "merkez_xy": list(site.center[::-1]), "cap_piksel": round(site.diameter, 3),
        "eksen_boyu_piksel": round(length, 3), "silinen_piksel": count,
        "dogrulama_noktalari_xy": [list(anchor[::-1]) for anchor in site.anchors],
        "dallanma_adayi_xy": list(site.junction[::-1]) if site.junction else None,
        "referans_maske": f"referans_maskeler/{sample}",
        "bozulmus_maske": damaged_path.as_posix(), "yakin_plan": zoom_path.as_posix(),
        **{f"once_{key}": base[key] for key in METRICS},
        **{f"sonra_{key}": after[key] for key in METRICS},
        **{f"fark_{key}": after[key] - base[key] for key in METRICS},
    }


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def source_hashes(sources):
    hashes = {}
    for name, path in sources.items():
        with path.open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def main():
    sources = {name: TRAIN_DIR / "Ground truth" / name for name in SAMPLES}
    before_hashes = source_hashes(sources)
    rng = np.random.default_rng(SEED)
    results, rejected, comparisons, searches, skipped = [], [], [], [], []
    for folder in ("referans_maskeler", "bozulmus_maskeler", "yakin_planlar"):
        (OUTPUT / folder).mkdir(parents=True, exist_ok=True)

    for name, source in sources.items():
        pixels, _ = read_png(source)
        mask = mask_plane(pixels) > 0
        if not mask.any():
            skipped.append({"dosya": name, "neden": "Boş damar maskesi."})
            continue
        topology = analyze_mask(mask)
        base = measurements(mask, topology)
        pools = []
        for kind in TYPES:
            pool, stats = evaluate_sites(mask, topology[0], kind, rng, name, rejected)
            pools.append(pool)
            searches.append({"dosya": name, "tur": kind, **stats})
            print(f"{name} {kind}: {stats}", flush=True)
        if not all(pools):
            skipped.append({"dosya": name, "neden": "İki türde de üç boyutta doğrulanan konum bulunamadı."})
            continue
        save_mask(mask, OUTPUT / "referans_maskeler" / name)
        normal, branch = match_sites(*pools)
        for size in SCALES:
            normal_row, branch_row = [
                save_example(mask, base, name, kind, group[0], size, *group[1][size])
                for kind, group in zip(TYPES, (normal, branch), strict=True)
            ]
            results.extend((normal_row, branch_row))
            n, b = normal_row["silinen_piksel"], branch_row["silinen_piksel"]
            comparisons.append({
                "dosya": name, "boyut": size, "normal_silinen": n, "dallanma_yakini_silinen": b,
                "alan_farki_yuzde": round(100 * pixel_difference(n, b), 3),
                **{f"normal_fark_{key}": normal_row[f"fark_{key}"] for key in METRICS},
                **{f"dallanma_fark_{key}": branch_row[f"fark_{key}"] for key in METRICS},
            })

    after_hashes = source_hashes(sources)
    if before_hashes != after_hashes:
        raise RuntimeError("Ham maske SHA-256 değeri işlem sırasında değişti.")
    write_csv(OUTPUT / "gap_summary.csv", results, list(results[0]) if results else ["dosya", "tur", "boyut"])
    write_csv(OUTPUT / "gap_comparisons.csv", comparisons,
              list(comparisons[0]) if comparisons else ["dosya", "boyut"])
    write_csv(OUTPUT / "invalid_gaps.csv", rejected,
              ["dosya", "tur", "boyut", "x", "y", "cap_piksel", "silinen_piksel", "neden"])
    write_json(OUTPUT / "invalid_gaps.json", rejected)
    write_json(OUTPUT / "gap_summary.json", {
        "seed": SEED, "koordinatlar": "Sıfır tabanlı [x, y].",
        "yontem": "8-komşuluk, Zhang iskeleti ve yerel damar eksenine dik dikdörtgen kesi.",
        "cap": "Merkezdeki Öklid uzaklık dönüşümünün iki katı eksi 1 piksel.",
        "kesi_boyu_cap_carpanlari": SCALES,
        "dogrulama": "Önceden bağlı iki damar noktası ayrılır ve maske bileşeni tam ikiye bölünür. "
                      "Dallanma adayı korunur ve yakın tarafta kalır.",
        "dallanma_adayi_secimi": "Adaya bağlı en az üç iskelet kolu, aday çevresindeki "
                                "iki eş merkezli çember arasındaki halkayı geçmelidir.",
        "alan_farki": "İki silinen alanın mutlak farkı, büyük olan alana bölünür.",
        "not": ANATOMY_NOTE,
        "ham_maske_sha256_once": before_hashes, "ham_maske_sha256_sonra": after_hashes,
        "gecerli_secili_ornek": len(results), "gecersiz_deneme": len(rejected),
        "tarama": searches, "atlanan_maskeler": skipped, "sonuclar": results, "karsilastirmalar": comparisons,
    })
    print(f"Seçili geçerli örnek: {len(results)} · Geçersiz deneme: {len(rejected)} · {OUTPUT}")
    return int(len(results) != len(SAMPLES) * len(TYPES) * len(SCALES))


if __name__ == "__main__":
    raise SystemExit(main())
