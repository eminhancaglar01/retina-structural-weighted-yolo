"""Yalnızca fotoğraf, bozulmuş maske ve YOLO kutularıyla damar köprüsü önerir."""

import argparse
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

from generate_gaps import NEIGHBORS, follow
from inspect_dataset import mask_plane, read_png


KERNEL = np.ones((3, 3), dtype=np.uint8)
DEGREE = KERNEL.copy()
DEGREE[1, 1] = 0


@dataclass(frozen=True)
class Parameters:
    confidence: float = .68
    ambiguity: float = .09
    contrast_fraction: float = .36
    support: float = .60


def bounds(box, padding, shape):
    x0, y0, x1, y1 = box
    height, width = shape
    return (max(0, int(np.floor(x0 - padding))), max(0, int(np.floor(y0 - padding))),
            min(width, int(np.ceil(x1 + padding))), min(height, int(np.ceil(y1 + padding))))


def inside(points, box):
    x0, y0, x1, y1 = box
    return (points[:, 0] >= x0) & (points[:, 0] < x1) & (points[:, 1] >= y0) & (points[:, 1] < y1)


def endpoints(mask, in_box, offset):
    skeleton = skeletonize(mask, method="zhang")
    degree = cv2.filter2D(skeleton.astype(np.uint8), -1, DEGREE, borderType=cv2.BORDER_CONSTANT)
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    points = np.argwhere(skeleton & (degree == 1))
    eligible = inside(points[:, ::-1] + offset, in_box)
    height, width = mask.shape
    tips = []
    for row, col in points[eligible]:
        # Kırpılmış ROI sınırındaki uçları kullanma, yön izine yer bırak.
        if min(row, col, height - 1 - row, width - 1 - col) < 19:
            continue
        first = next((row + dy, col + dx) for dy, dx in NEIGHBORS if skeleton[row + dy, col + dx])
        trace = np.asarray(follow(skeleton, degree, (row, col), first, 16))
        if len(trace) < 4:
            continue
        tip = np.array([col, row], dtype=float)
        inner = trace[2:13, ::-1]
        tangent = tip - inner.mean(axis=0)
        norm = np.linalg.norm(tangent)
        if norm < 2:
            continue
        radius = max(1.0, float(np.median(distance[tuple(trace[2:13].T)]) - .5))
        tips.append((tip, tangent / norm, radius, inner))
    return tips


def flank_contrast(green, mask, points, normal, radius):
    """Orta çizgi ile iki yandaki maske dışı geçerli piksellerin kontrastı."""
    center = np.rint(points).astype(int)
    displacement = normal * (1.65 * radius + 2.0)
    left = np.rint(points - displacement).astype(int)
    right = np.rint(points + displacement).astype(int)
    boundary = (0, 0, mask.shape[1], mask.shape[0])
    valid = inside(center, boundary) & inside(left, boundary) & inside(right, boundary)
    center, left, right = center[valid], left[valid], right[valid]
    if not len(center):
        return np.empty(0)
    cy, cx = center.T[::-1]
    ly, lx = left.T[::-1]
    ry, rx = right.T[::-1]
    a, b = green[ly, lx], green[ry, rx]
    g = green[cy, cx]
    usable = (~mask[ly, lx] & ~mask[ry, rx] & (a >= 12) & (b >= 12) & (g >= 5))
    return ((a.astype(float) + b) * .5 - g)[usable]


def bridge(mask, line, radius_a, radius_b):
    """Uç yarıçapları arasında doğrusal kalınlık geçişi oluştur."""
    painted = np.zeros(mask.shape, np.uint8)
    for point, radius in zip(line, np.linspace(radius_a, radius_b, len(line)), strict=True):
        center = tuple(np.rint(point).astype(int).tolist())
        cv2.circle(painted, center, max(1, round(.82 * radius)), 1, thickness=-1)
    return (painted != 0) & ~mask


def touch_risk(added, labels, tip_a, tip_b, radius_a, radius_b):
    """Sekiz komşulukta üçüncü damara ve orta yol boyunca eski damara teması denetle."""
    a, b = (int(labels[int(p[1]), int(p[0])]) for p in (tip_a, tip_b))
    if not a or not b or a == b:
        return "ayni_bilesen_veya_gecersiz_uc"
    contact = cv2.dilate(added.astype(np.uint8), KERNEL).astype(bool) & (labels > 0)
    y, x = np.nonzero(contact)
    if set(labels[y, x].tolist()) != {a, b}:
        return "ucuncu_damar_veya_eksik_temas"
    points = np.column_stack((x, y))
    far_a = np.linalg.norm(points - tip_a, axis=1) > 2.0 * radius_a + 4
    far_b = np.linalg.norm(points - tip_b, axis=1) > 2.0 * radius_b + 4
    if np.any(far_a & far_b):
        return "yol_ortasinda_damar_temasi"
    if cv2.connectedComponents(added.astype(np.uint8), connectivity=8)[0] != 2:
        return "eklenen_yol_tek_parca_degil"
    return ""


def candidate(first, second, mask, labels, green, predicted, allowed, offset, parameters):
    a, direction_a, radius_a, trace_a = first
    b, direction_b, radius_b, trace_b = second
    vector = b - a
    distance = float(np.linalg.norm(vector))
    x0, y0, x1, y1 = predicted
    diagonal = float(np.hypot(x1 - x0, y1 - y0))
    limit = min(82, max(24, 1.6 * diagonal + 15))
    record = {
        "uclar_xy": [(a + offset).astype(int).tolist(), (b + offset).astype(int).tolist()],
        "mesafe": distance, "caplar": [2 * radius_a + 1, 2 * radius_b + 1],
        "yon_kosinusu": None, "kalinlik_orani": None, "kontrast_mevcut": None,
        "kontrast_yol": None, "kontrast_orani": None, "kanit_destegi": None, "puan": None,
        "durum": None,
    }
    if not 3 <= distance <= limit:
        record["durum"] = "mesafe"
        return record, None
    direction = vector / distance
    align_a, align_b = float(direction_a @ direction), float(direction_b @ -direction)
    match = min(radius_a, radius_b) / max(radius_a, radius_b)
    record.update(yon_kosinusu=[align_a, align_b], kalinlik_orani=match)
    if min(align_a, align_b) < .30 or match < .45:
        record["durum"] = "yon_veya_kalinlik_uyumsuz"
        return record, None

    line = np.linspace(a, b, 2 + int(distance * 2))
    pixels = np.unique(np.rint(line).astype(int), axis=0)
    missing = pixels[~mask[pixels[:, 1], pixels[:, 0]]]
    core = np.array([x0 - 3, y0 - 3, x1 + 3, y1 + 3])
    if not len(missing) or not inside(missing + offset, core).any():
        record["durum"] = "tahmin_kutusunu_kesmiyor"
        return record, None
    added = bridge(mask, line, radius_a, radius_b)
    zy, zx = np.nonzero(added)
    if not len(zx) or len(zx) > max(36, 2.4 * (x1 - x0) * (y1 - y0)) or not inside(
        np.column_stack((zx, zy)) + offset, allowed
    ).all():
        record["durum"] = "ekleme_alani_sinir_disi"
        return record, None
    risk = touch_risk(added, labels, a, b, radius_a, radius_b)
    if risk:
        record["durum"] = risk
        return record, None

    normal_a = np.array([-direction_a[1], direction_a[0]])
    normal_b = np.array([-direction_b[1], direction_b[0]])
    existing = np.r_[flank_contrast(green, mask, trace_a, normal_a, radius_a),
                     flank_contrast(green, mask, trace_b, normal_b, radius_b)]
    evidence = flank_contrast(green, mask, missing, np.array([-direction[1], direction[0]]),
                              (radius_a + radius_b) / 2)
    if len(existing) < 4 or len(evidence) < max(2, .45 * len(missing)):
        record["durum"] = "goruntu_ornekleri_yetersiz"
        return record, None
    vessel_contrast, path_contrast = float(np.median(existing)), float(np.median(evidence))
    relative = path_contrast / max(1.0, vessel_contrast)
    support = float(np.mean(evidence >= max(2.0, .20 * vessel_contrast)))
    coverage = float(inside(missing + offset, core).mean())
    score = (.30 * (align_a + align_b) / 2 + .12 * match + .10 * (1 - distance / limit) +
             .34 * (.6 * np.clip(relative, 0, 1) + .4 * support) + .14 * coverage)
    record.update(kontrast_mevcut=vessel_contrast, kontrast_yol=path_contrast, kontrast_orani=relative,
                  kanit_destegi=support, puan=float(score), ek_piksel=len(zx))
    if vessel_contrast < 5 or path_contrast < 2 or relative < parameters.contrast_fraction or support < parameters.support:
        record["durum"] = "goruntu_kaniti_yetersiz"
        return record, None
    record["durum"] = "aday"
    return record, added


def repair_vessels(photo, damaged, detections, parameters=Parameters()):
    """Kutu biçimi [x0, y0, x1, y1, güven]; referans maskesi bu arayüze girmez."""
    if photo.ndim != 3 or photo.shape[:2] != damaged.shape or photo.shape[2] < 3 or damaged.ndim != 2:
        raise ValueError("Fotoğraf ve ikili damar maskesi aynı boyutta olmalı.")
    result = damaged.astype(bool, copy=True)
    labels = None
    decisions = []
    for box in sorted(detections, key=lambda row: -row[4]):
        predicted = list(map(float, box[:4]))
        record = {"kutu_xyxy": predicted, "yolo_guven": float(box[4]), "adaylar": [],
                  "kabul": False, "neden": None, "secilen": None}
        decisions.append(record)
        x0, y0, x1, y1 = predicted
        if not np.isfinite(box).all() or x1 <= x0 or y1 <= y0 or max(x1-x0, y1-y0) > 135:
            record["neden"] = "gecersiz_veya_asiri_buyuk_kutu"
            continue
        padding = min(38, max(14, .65 * max(x1-x0, y1-y0)))
        allowed = bounds(predicted, padding, result.shape)
        left, top, right, bottom = bounds(predicted, padding + 24, result.shape)
        if right-left < 40 or bottom-top < 40:
            record["neden"] = "goruntu_sinirinda_yetersiz_baglam"
            continue
        roi = np.s_[top:bottom, left:right]
        offset = np.array([left, top])
        local = result[roi]
        tips = endpoints(local, allowed, offset)
        record["uc_sayisi"] = len(tips)
        if len(tips) < 2:
            record["neden"] = "yeterli_uc_yok"
            continue
        if len(tips) > 28:
            record["neden"] = "uc_belirsizligi"
            continue
        if labels is None:
            labels = cv2.connectedComponents(result.astype(np.uint8), connectivity=8)[1]
        candidates = []
        for first, second in combinations(tips, 2):
            evidence, added = candidate(first, second, local, labels[roi], photo[roi][..., 1],
                                        predicted, allowed, offset, parameters)
            record["adaylar"].append(evidence)
            if added is not None:
                candidates.append((evidence, added))
        candidates.sort(key=lambda item: -item[0]["puan"])
        if not candidates:
            record["neden"] = "guvenli_aday_yok"
        elif candidates[0][0]["puan"] < parameters.confidence:
            record["neden"] = "aday_puani_yetersiz"
        elif len(candidates) > 1 and candidates[0][0]["puan"] - candidates[1][0]["puan"] < parameters.ambiguity:
            record["neden"] = "benzer_guvenli_adaylar"
        else:
            selected, added = candidates[0]
            result[roi] |= added
            labels = None
            record.update(kabul=True, neden="guvenli_kopru", secilen=selected)
    return result, decisions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("photo", "mask", "boxes", "output", "audit"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    with Image.open(args.photo) as image:
        photo = np.asarray(image.convert("RGB"))
    mask = mask_plane(read_png(args.mask)[0]) > 0
    repaired, audit = repair_vessels(photo, mask, json.loads(args.boxes.read_text(encoding="utf-8")))
    Image.fromarray(repaired.astype(np.uint8) * 255).save(args.output)
    args.audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
