"""FIVES eğitim bölümünden 512 piksellik YOLO kopukluk pilotu hazırlar."""

import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from analyze_topology import SAMPLES, TRAIN_DIR, analyze_mask
from compute_structural_weight import fixed_impact, structural_weight
from generate_gaps import (
    SCALES, SEED, TYPES, candidate_sites, cut_window, validate_cut, write_csv, write_json,
)
from inspect_dataset import PROJECT_ROOT, mask_plane, png_paths, read_png

import matplotlib.pyplot as plt


OUTPUT = PROJECT_ROOT / "data" / "processed" / "yolo_gap_pilot"
SIZE = 512
PILOT_COUNTS = {"train": 30, "val": 10}
EMPTY = {"447_G.png", "448_G.png"}
BANDS = ((7, 12), (12, 19), (19, 28.01))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot(photos, masks):
    return {name: {"foto": sha256(photos[name]), "maske": sha256(masks[name])} for name in photos}


def make_split(photo_hashes, rng, val_count=118, required_train=SAMPLES):
    # Bayt düzeyinde aynı fotoğraflar farklı kimlik taşısa da aynı bölümde kalır.
    groups = defaultdict(list)
    for name, digest in sorted(photo_hashes.items()):
        groups[digest].append(name)
    group_list = list(groups.values())
    val = []
    for index in rng.permutation(len(group_list)):
        group = group_list[index]
        if not set(group).intersection(required_train) and len(val) + len(group) <= val_count:
            val.extend(group)
        if len(val) == val_count:
            break
    if len(val) != val_count:
        raise ValueError("Kaynak fotoğraf grupları doğrulama bölümünün istenen boyutuna uymuyor.")
    train = sorted(photo_hashes.keys() - set(val))
    return {"train": list(map(str, rng.permutation(train))), "val": val}


def crop_origin(center, shape, rng):
    height, width = shape
    cy, cx = center
    origin = []
    for point, dimension in ((cx, width), (cy, height)):
        # Merkez konumu değişken, kesi ve çevresi için her kenarda en az 48 piksel var.
        low = max(0, point - (SIZE - 49))
        high = min(dimension - SIZE, point - 48)
        if low > high:
            raise ValueError("Kesi güvenli biçimde 512 piksellik parçaya sığmıyor.")
        origin.append(int(rng.integers(low, high + 1)))
    return tuple(origin)


def patch(array, origin):
    x, y = origin
    return array[y:y + SIZE, x:x + SIZE]


def removal_box(removed):
    y, x = np.nonzero(removed)
    if not len(x):
        raise ValueError("Silinen bölge parçada bulunmuyor.")
    return int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)


def yolo_box(box):
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= SIZE and 0 <= y0 < y1 <= SIZE):
        raise ValueError("Piksel kutusu görüntü sınırları dışında.")
    return ((x0 + x1) / (2 * SIZE), (y0 + y1) / (2 * SIZE),
            (x1 - x0) / SIZE, (y1 - y0) / SIZE)


def encode_channels(photo_rgb, damaged):
    # PNG ve model tensörü sırası yeşil fotoğraf kanalı, gri fotoğraf, bozulmuş maskedir.
    gray = cv2.cvtColor(photo_rgb, cv2.COLOR_RGB2GRAY)
    return np.stack((photo_rgb[..., 1], gray, damaged.astype(np.uint8) * 255), axis=-1)


def gap_context(mask, skeleton):
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    degree = cv2.filter2D(skeleton.astype(np.uint8), -1, kernel, borderType=cv2.BORDER_CONSTANT)
    junction_pixels = skeleton & (degree >= 3)
    diameter = 2 * cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) - 1
    distance = cv2.distanceTransform((~junction_pixels).astype(np.uint8),
                                     cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return degree, junction_pixels, diameter, distance, count, labels


def select_gaps(mask, skeleton, junctions, context, kind, band, rng, rejections, source):
    degree, junction_pixels, diameter, distance, original_count, labels = context
    lo, hi = band
    preferred = np.where((diameter >= lo) & (diameter < hi), diameter, 0)
    tried = set()
    for diameters, limit in ((preferred, 35), (diameter, 130)):
        attempts = 0
        for site in candidate_sites(skeleton, degree, diameters, distance, kind, rng):
            if site.center in tried:
                continue
            tried.add(site.center)
            attempts += 1
            cuts = {}
            for name, scale in SCALES.items():
                length = scale * site.diameter
                count, reason = validate_cut(mask, labels, original_count, junction_pixels, site, length)
                if reason:
                    rejections.append({"kaynak": source, "tur": kind, "boyut": name,
                                       "merkez_xy": list(site.center[::-1]), "neden": reason})
                else:
                    cuts[name] = (length, count)
            counts = [value[1] for value in cuts.values()]
            ordered = all(first < second for first, second in zip(counts, counts[1:]))
            if len(cuts) == len(SCALES) and not ordered:
                rejections.append({"kaynak": source, "tur": kind, "boyut": "uc_boyut",
                                   "merkez_xy": list(site.center[::-1]),
                                   "neden": "Üç boyutta silinen piksel sayısı kesin artmıyor."})
            if len(cuts) == len(SCALES) and ordered:
                exclusion = np.zeros_like(mask)
                window, removed = cut_window(mask, site, cuts["buyuk"][0])
                exclusion[window] = removed
                variants = {}
                for size, (length, count) in cuts.items():
                    window, removed = cut_window(mask, site, length)
                    damaged = mask.copy()
                    damaged[window] &= ~removed
                    scores = fixed_impact(mask, damaged, skeleton, junctions,
                                          site.center[::-1], labels, exclusion)
                    importance, weight = structural_weight(scores)
                    if weight is None:
                        rejections.append({"kaynak": source, "tur": kind, "boyut": size,
                                           "merkez_xy": list(site.center[::-1]),
                                           "neden": "Sabit nokta kümesinde ağırlık tanımsız."})
                        break
                    variants[size] = (damaged, count, scores, importance, weight)
                if len(variants) == 3:
                    return site, variants, len(tried)
            if attempts >= limit:
                break
    return None, {}, len(tried)


def save_sample(root, split, source, name, photo, damaged, origin, box=None, metadata=None):
    image = f"images/{split}/{name}.png"
    label = f"labels/{split}/{name}.txt"
    encoded = encode_channels(patch(photo, origin), patch(damaged, origin))
    Image.fromarray(encoded).save(root / image, compress_level=3)
    (root / label).write_text(
        "" if box is None else "0 " + " ".join(f"{v:.10f}" for v in yolo_box(box)) + "\n",
        encoding="ascii",
    )
    return {"kaynak": source, "bolum": split, "goruntu": image, "etiket": label,
            "parca_sol_ust_xy": list(origin), "kutu_xyxy": box, **(metadata or {})}


def negative_origin(skeleton, excluded, rng):
    # Negatif parça aynı çalışma maskesinin yapay kesiden uzak bir damar bölgesinden gelir.
    points = np.argwhere(skeleton)
    for index in rng.permutation(len(points)):
        y, x = map(int, points[index])
        if not (48 <= x < skeleton.shape[1] - 48 and 48 <= y < skeleton.shape[0] - 48):
            continue
        origin = crop_origin((y, x), skeleton.shape, rng)
        if not patch(excluded, origin).any():
            return origin
    raise ValueError("Kesi dışındaki damar üzerinde negatif parça bulunamadı.")


def prepare_source(root, split, index, source, photos, masks, rng, rejections, allow_missing=False):
    mask = mask_plane(read_png(masks[source])[0]) > 0
    if not mask.any():
        raise ValueError(f"Pilot listesinde boş maske: {source}")
    with Image.open(photos[source]) as image:
        photo = np.array(image.convert("RGB"))
    if photo.shape[:2] != mask.shape:
        raise ValueError(f"Fotoğraf ve maske boyutu uyuşmuyor: {source}")
    skeleton, _, junctions, _ = analyze_mask(mask)
    context = gap_context(mask, skeleton)
    records, searched = [], []
    negative_mask = None
    for offset, kind in enumerate(TYPES):
        band = BANDS[(index + offset) % len(BANDS)]
        site, variants, attempts = select_gaps(
            mask, skeleton, junctions, context, kind, band, rng, rejections, source,
        )
        searched.append({"kaynak": source, "tur": kind, "konum_denemesi": attempts,
                         "secildi": site is not None, "hedef_cap_araligi": band})
        if site is None:
            continue
        origin = crop_origin(site.center, mask.shape, rng)
        for size, (damaged, count, scores, score, weight) in variants.items():
            deleted = patch(mask, origin) & ~patch(damaged, origin)
            if int(deleted.sum()) != count:
                raise ValueError("Parça, silinen bölgenin tamamını içermiyor.")
            box = removal_box(deleted)
            records.append(save_sample(
                root, split, source, f"{Path(source).stem}_{kind}_{size}", photo, damaged, origin, box,
                {"tur": kind, "boyut": size, "merkez_xy": list(site.center[::-1]),
                 "dallanma_adayi_xy": site.junction[::-1] if site.junction else None,
                 "cap_piksel": site.diameter, "silinen_piksel": count, "baglanti": scores,
                 "S": score, "w": weight},
            ))
        negative_mask = variants["buyuk"][0]
    if negative_mask is None:
        if not allow_missing:
            raise ValueError(f"Bu kaynakta doğrulanmış kesi bulunamadı: {source}")
        negative_mask = mask.copy()
    origin = negative_origin(skeleton, mask & ~negative_mask, rng)
    records.append(save_sample(root, split, source, f"{Path(source).stem}_negatif",
                               photo, negative_mask, origin))
    return records, searched


def plot_labels(root, records, photos):
    from matplotlib.patches import Rectangle

    selected = []
    for split in PILOT_COUNTS:
        group = [record for record in records if record["bolum"] == split]
        selected.extend(next(r for r in group if r.get("tur") == kind and r.get("boyut") == "orta")
                        for kind in TYPES)
        selected.append(next(r for r in group if r["kutu_xyxy"] is None))
    fig, axes = plt.subplots(2, 6, figsize=(15, 6), layout="constrained")
    fig.suptitle("YOLO kopukluk pilotu · Etiket denetimi", fontsize=17)
    for row, group in zip(axes, (selected[:3], selected[3:]), strict=True):
        for column, record in enumerate(group):
            left, right = row[2 * column:2 * column + 2]
            with Image.open(photos[record["kaynak"]]) as picture:
                left.imshow(patch(np.array(picture.convert("RGB")), record["parca_sol_ust_xy"]))
            with Image.open(root / record["goruntu"]) as encoded:
                right.imshow(np.asarray(encoded)[..., 2], cmap="gray", vmin=0, vmax=255)
            name = "Eğitim" if record["bolum"] == "train" else "Doğrulama"
            left.set_title(f"{name} · {record['kaynak']}", fontsize=9)
            right.set_title("Bozulmuş maske" if record["kutu_xyxy"] else "Negatif parça", fontsize=9)
            for ax in (left, right):
                if record["kutu_xyxy"]:
                    x0, y0, x1, y1 = record["kutu_xyxy"]
                    ax.add_patch(Rectangle((x0 - .5, y0 - .5), x1 - x0, y1 - y0,
                                           fill=False, linewidth=1.4, edgecolor="#ff4c4c"))
                ax.set_axis_off()
    fig.savefig(root / "etiket_ornekleri.png", dpi=220, facecolor="white")
    plt.close(fig)


def validate_dataset(root, records, partitions, hashes, photos, masks):
    from ultralytics import __version__
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.utils import DEFAULT_CFG, YAML

    config = YAML.load(root / "data.yaml")
    assert config["names"] == {0: "gap"}
    photo_sets = [{hashes[name]["foto"] for name in partitions[split]} for split in PILOT_COUNTS]
    assert photo_sets[0].isdisjoint(photo_sets[1])
    by_image = {r["goruntu"]: r for r in records}
    assert len(by_image) == len(records)
    original_channels = {}
    for record in records:
        source = record["kaynak"]
        assert source in partitions[record["bolum"]]
        if source not in original_channels:
            original_channels.clear()
            with Image.open(photos[source]) as photo:
                rgb = np.array(photo.convert("RGB"))
            original_channels[source] = (rgb[..., 1].copy(), cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
                                         mask_plane(read_png(masks[source])[0]) > 0)
        green, gray, mask = original_channels[source]
        origin = record["parca_sol_ust_xy"]
        with Image.open(root / record["goruntu"]) as im:
            image = np.asarray(im)
        assert image.shape == (SIZE, SIZE, 3)
        assert np.array_equal(image[..., 0], patch(green, origin))
        assert np.array_equal(image[..., 1], patch(gray, origin))
        assert np.isin(image[..., 2], (0, 255)).all()
        damaged = image[..., 2] != 0
        reference = patch(mask, origin)
        assert not (damaged & ~reference).any()
        deleted = reference & ~damaged
        if record["kutu_xyxy"] is None:
            assert not deleted.any()
        else:
            assert int(deleted.sum()) == record["silinen_piksel"]
            assert removal_box(deleted) == record["kutu_xyxy"]
            assert structural_weight(record["baglanti"]) == (record["S"], record["w"])
    for split in PILOT_COUNTS:
        actual = {f"images/{split}/{p.name}" for p in (root / config[split]).glob("*.png")}
        expected = {r["goruntu"] for r in records if r["bolum"] == split}
        assert actual == expected
        assert {p.stem for p in (root / f"labels/{split}").glob("*.txt")} == {
            Path(name).stem for name in expected
        }
        # Dataset sınıfı PNG'yi BGR okur ve Format katmanı CHW RGB sırasına çevirir.
        dataset = YOLODataset(img_path=str(root / config[split]), data=config,
                              task="detect", imgsz=SIZE, augment=False, hyp=DEFAULT_CFG, cache=False)
        assert len(dataset) == len(expected)
        for index, filename in enumerate(dataset.im_files):
            record = by_image[Path(filename).relative_to(root).as_posix()]
            item = dataset[index]
            with Image.open(filename) as im:
                rgb = np.asarray(im)
            assert np.array_equal(item["img"].numpy(), rgb.transpose(2, 0, 1))
            if record["kutu_xyxy"] is None:
                assert not (root / record["etiket"]).read_text(encoding="ascii").strip()
                assert item["bboxes"].shape == (0, 4)
            else:
                tokens = (root / record["etiket"]).read_text(encoding="ascii").split()
                assert len(tokens) == 5 and tokens[0] == "0"
                assert np.allclose(item["bboxes"].numpy(), [yolo_box(record["kutu_xyxy"])], atol=1e-7)
                assert item["cls"].numpy().tolist() == [[0.0]]
        (root / "labels" / f"{split}.cache").unlink(missing_ok=True)
    return __version__


def main():
    started = perf_counter()
    if OUTPUT.exists():
        raise FileExistsError(f"Mevcut pilot klasörünün üzerine yazılmayacak: {OUTPUT}")
    photos = png_paths(TRAIN_DIR / "Original")
    masks = png_paths(TRAIN_DIR / "Ground truth")
    if photos.keys() != masks.keys() or len(photos) != 600:
        raise ValueError("FIVES eğitim bölümü 600 eşleşen kaynak içermeli.")
    old_inspection = json.loads((PROJECT_ROOT / "runs/dataset_inspection/dataset_summary.json")
                                .read_text(encoding="utf-8"))
    assert {Path(name).name for name in old_inspection["train"]["bos_maskeler"]} == EMPTY
    assert all(not mask_plane(read_png(masks[name])[0]).any() for name in EMPTY)
    hashes_before = snapshot(photos, masks)
    rng = np.random.default_rng(SEED)
    partitions = make_split({name: value["foto"] for name, value in hashes_before.items()
                             if name not in EMPTY}, rng)
    assert set(SAMPLES) <= set(partitions["train"])
    assert tuple(map(len, partitions.values())) == (480, 118)
    pilot = {"train": [*SAMPLES, *[name for name in partitions["train"] if name not in SAMPLES][:27]],
             "val": partitions["val"][:PILOT_COUNTS["val"]]}
    split_seconds = perf_counter() - started
    records, searches, rejections = [], [], []
    with TemporaryDirectory(prefix="fives-gap-pilot-", dir=OUTPUT.parent) as temp:
        root = Path(temp) / OUTPUT.name
        for split in PILOT_COUNTS:
            for kind in ("images", "labels"):
                (root / kind / split).mkdir(parents=True)
        write_json(root / "source_split.json", {"seed": SEED, "bos_maskeler": sorted(EMPTY),
                                                **partitions, "pilot": pilot})
        (root / "data.yaml").write_text("train: images/train\nval: images/val\nchannels: 3\nnames:\n  0: gap\n",
                                        encoding="utf-8")
        generating = perf_counter()
        for split in PILOT_COUNTS:
            for index, source in enumerate(pilot[split]):
                current, searched = prepare_source(root, split, index, source, photos, masks, rng, rejections)
                records.extend(current)
                searches.extend(searched)
                print(f"{split} {index + 1}/{PILOT_COUNTS[split]} · {source} · {len(current)} parça", flush=True)
        generation_seconds = perf_counter() - generating
        validating = perf_counter()
        version = validate_dataset(root, records, partitions, hashes_before, photos, masks)
        if snapshot(photos, masks) != hashes_before:
            raise RuntimeError("FIVES eğitim kaynaklarının SHA-256 özeti değişti.")
        if any(not any(r.get("tur") == kind and r["bolum"] == split for r in records)
               for split in PILOT_COUNTS for kind in TYPES):
            raise ValueError("Bir pilot bölümünde kopukluk türlerinden biri eksik.")
        plot_labels(root, records, photos)
        positives = [r for r in records if r["kutu_xyxy"] is not None]
        fields = sorted({field for row in records for field in row if field != "baglanti"})
        rows = [{**{key: row.get(key) for key in fields},
                 **{key: score["oran"] for key, score in row.get("baglanti", {}).items()}}
                for row in records]
        score_fields = list(positives[0]["baglanti"])
        write_csv(root / "annotations.csv", rows, [*fields, *score_fields])
        write_json(root / "annotations.json", records)
        write_json(root / "invalid_attempts.json", rejections)
        weights = np.array([r["w"] for r in positives])
        report = {
            "ultralytics": version, "seed": SEED, "parca_piksel": SIZE,
            "kanallar_model_RGB": ["Orijinal fotoğrafın yeşil kanalı",
                                    "Orijinal fotoğrafın gri parlaklığı", "Çalışma maskesi 0/255"],
            "gecerli_pozitif": len(positives), "negatif": len(records) - len(positives),
            "gecersiz_kesi": len(rejections), "konum_taramalari": searches,
            "konum_secilemeyen": [r for r in searches if not r["secildi"]],
            "ret_nedenleri": dict(Counter(r["neden"] for r in rejections)),
            "dagilim": {split: dict(Counter(r.get("tur", "negatif")
                            for r in records if r["bolum"] == split)) for split in PILOT_COUNTS},
            "cap_piksel_aralik": [min(r["cap_piksel"] for r in positives),
                                 max(r["cap_piksel"] for r in positives)],
            "agirlik_kantilleri_min_q1_medyan_q3_maks": np.quantile(weights, [0, .25, .5, .75, 1]).tolist(),
            "agirlik_ortalama": float(weights.mean()),
            "ham_egitim_dosyasi_sha256_eslesen": 2 * len(hashes_before),
            "ayrim_saniye": split_seconds, "uretim_saniye": generation_seconds,
            "dogrulama_saniye": perf_counter() - validating,
            "toplam_saniye": perf_counter() - started,
            "598_kaynak_uretim_tahmini_saniye": generation_seconds * 598 / sum(PILOT_COUNTS.values()),
        }
        write_json(root / "pilot_report.json", report)
        shutil.move(root, OUTPUT)
    print(f"Pilot hazır · {OUTPUT} · {len(positives)} pozitif, {len(records) - len(positives)} negatif")


if __name__ == "__main__":
    main()
