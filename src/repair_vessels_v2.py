"""Yerel damar yönüyle Bézier adayları ve kanıta duyarlı köprü genişliği."""

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from repair_vessels import bounds, endpoints, flank_contrast, inside, touch_risk


@dataclass(frozen=True)
class Parameters:
    confidence: float = .69
    ambiguity: float = .09
    contrast_fraction: float = .36
    support: float = .60
    width_cap: float = .82


def paths(a, b, out_a, out_b):
    """Kiriş ve uç teğetlerinin olası iki uzunluğuyla kübik eğriler."""
    distance = np.linalg.norm(b-a)
    t = np.linspace(0, 1, max(9, int(3*distance)+1))[:, None]
    yield "dogru", a + t * (b-a)
    for factor in (.28, .43):
        p1, p2 = a + factor*distance*out_a, b + factor*distance*out_b
        curve = (1-t)**3*a + 3*(1-t)**2*t*p1 + 3*(1-t)*t**2*p2 + t**3*b
        yield f"bezier_{factor:.2f}", curve


def geometry(path, direction, chord):
    differences = np.diff(path, axis=0)
    steps = np.linalg.norm(differences, axis=1)
    if np.any(steps < 1e-6):
        return None
    tangents = differences / steps[:, None]
    if np.any(tangents @ direction <= 0) or steps.sum() > 1.24*chord:
        return None
    turn = float(np.arccos(np.clip(np.sum(tangents[1:]*tangents[:-1], axis=1), -1, 1)).sum())
    if turn > 1.65:
        return None
    vectors = np.gradient(path, axis=0)
    normals = np.column_stack((-vectors[:, 1], vectors[:, 0]))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    return turn, normals


def background(green, mask, points, normal, radii):
    offset = normal * (1.65*radii[:, None] + 2)
    left, right = (np.rint(points + sign*offset).astype(int) for sign in (-1, 1))
    frame = (0, 0, mask.shape[1], mask.shape[0])
    valid = inside(left, frame) & inside(right, frame)
    value = np.full(len(points), np.nan)
    i = np.flatnonzero(valid)
    ly, lx = left[i, ::-1].T
    ry, rx = right[i, ::-1].T
    a, b = green[ly, lx], green[ry, rx]
    usable = ~mask[ly, lx] & ~mask[ry, rx] & (a >= 12) & (b >= 12)
    value[i[usable]] = .5 * (a[usable].astype(float) + b[usable])
    return value


def adaptive_width(mask, green, line, normal, radii, flank, reference_contrast, cap):
    """Görüntüde iki yanda desteklenen şeridi yerel damar çapıyla sınırla."""
    width = np.maximum(1.0, cap*radii)
    frame = (0, 0, mask.shape[1], mask.shape[0])
    for fraction in (.55, .72):
        near, far = (np.rint(line + sign*normal*(fraction*radii[:, None])).astype(int)
                     for sign in (-1, 1))
        ok = np.isfinite(flank) & inside(near, frame) & inside(far, frame)
        i = np.flatnonzero(ok)
        dark = np.maximum(green[tuple(near[i, ::-1].T)], green[tuple(far[i, ::-1].T)])
        weak = i[flank[i] - dark < max(2., .24*reference_contrast)]
        width[weak] = np.minimum(width[weak], np.maximum(1., (fraction-.12)*radii[weak]))
    shape = np.zeros(mask.shape, np.uint8)
    for xy, radius in zip(np.rint(line).astype(int), width, strict=True):
        # Tabana yuvarlama aşırı büyümeyi sınırlar ve en az bir piksel yarıçap bırakır.
        cv2.circle(shape, tuple(xy.tolist()), max(1, int(np.floor(radius + .20))), 1, -1)
    return (shape > 0) & ~mask, width


def proposals(first, second, mask, labels, green, predicted, allowed, offset, param):
    a, out_a, ra, trace_a = first
    b, out_b, rb, trace_b = second
    distance = float(np.linalg.norm(b-a))
    ratio = min(ra, rb) / max(ra, rb)
    x0, y0, x1, y1 = predicted
    limit = min(82., max(24., 1.6*np.hypot(x1-x0, y1-y0)+15.))
    base = {"uclar_xy": [(p+offset).astype(int).tolist() for p in (a, b)], "mesafe": distance,
            "kalinlik_orani": ratio, "caplar": [2*ra+1, 2*rb+1], "puan": None}
    if not 3 <= distance <= limit:
        yield {**base, "durum": "mesafe"}, None
        return
    direction = (b-a)/distance
    dots = [float(out_a@direction), float(out_b@-direction)]
    base["yon_kosinusu"] = dots
    if ratio < .45 or min(dots) < .12:
        yield {**base, "durum": "kalinlik_uyumsuz" if ratio < .45 else "yon_uyumsuz"}, None
        return
    trace_reference = np.r_[flank_contrast(green, mask, trace_a, np.array([-out_a[1], out_a[0]]), ra),
                            flank_contrast(green, mask, trace_b, np.array([-out_b[1], out_b[0]]), rb)]
    contrast = float(np.median(trace_reference)) if len(trace_reference) >= 4 else 0
    if contrast < 5:
        yield {**base, "kontrast_mevcut": contrast, "durum": "mevcut_damar_kaniti_yetersiz"}, None
        return

    core = (x0-3, y0-3, x1+3, y1+3)
    frame = (0, 0, mask.shape[1], mask.shape[0])
    for kind, line in paths(a, b, out_a, out_b):
        info = {**base, "yol": kind, "kontrast_mevcut": contrast}
        geo = geometry(line, direction, distance)
        if geo is None or not inside(np.rint(line), frame).all() or (kind == "dogru" and min(dots) < .30):
            info["durum"] = "egrilik_yon_veya_sinir"
            yield info, None
            continue
        turn, normal = geo
        info["yon_degisim_radyan"] = turn
        radii = np.linspace(ra, rb, len(line))
        sky = background(green, mask, line, normal, radii)
        pixel = np.rint(line).astype(int)
        _, unique = np.unique(pixel, axis=0, return_index=True)
        unique.sort()
        yy, xx = pixel[unique, ::-1].T
        absent = unique[~mask[yy, xx]]
        if not len(absent) or not inside(pixel[absent]+offset, core).any():
            info["durum"] = "tahmin_kutusunu_kesmiyor"
            yield info, None
            continue
        obs = absent[np.isfinite(sky[absent])]
        if len(obs) < max(2, .45*len(absent)):
            info["durum"] = "goruntu_ornekleri_yetersiz"
            yield info, None
            continue
        contrasts = sky[obs] - green[tuple(pixel[obs, ::-1].T)]
        gap = float(np.median(contrasts))
        support = float(np.mean(contrasts >= max(2, .20*contrast)))
        relative = gap / contrast
        coverage = float(inside(pixel[absent]+offset, core).mean())
        score = (.25 * np.mean(dots) + .11*ratio + .08*(1-distance/limit)
                 + .07*(1-turn/1.65) + .36*(.6*np.clip(relative, 0, 1)+.4*support) + .13*coverage)
        info.update(puan=float(score), kontrast_yol=gap, kontrast_orani=relative, kanit_destegi=support,
                    yol_noktalari_xy=(line[::max(1, len(line)//32)]+offset).round(1).tolist())
        if gap < 2 or relative < param.contrast_fraction or support < param.support:
            info["durum"] = "goruntu_kaniti_yetersiz"
            yield info, None
            continue
        added, width = adaptive_width(mask, green, line, normal, radii, sky, contrast, param.width_cap)
        yy, xx = np.nonzero(added)
        info.update(ek_piksel=len(xx), ortalama_cizim_yaricapi=float(width.mean()))
        if not len(xx) or len(xx) > max(36, 2.4*(x1-x0)*(y1-y0)) or not inside(
            np.column_stack((xx, yy))+offset, allowed,
        ).all():
            info["durum"] = "ekleme_alani_sinir_disi"
            yield info, None
            continue
        danger = touch_risk(added, labels, a, b, ra, rb)
        info["durum"] = danger or "aday"
        yield info, None if danger else added


def repair_vessels(photo, damaged, detections, parameters=Parameters()):
    if photo.ndim != 3 or damaged.ndim != 2 or photo.shape[:2] != damaged.shape or photo.shape[2] < 3:
        raise ValueError("Fotoğraf ve ikili damar maskesi aynı boyutta olmalı.")
    result = damaged.astype(bool, copy=True)
    labels, decisions = None, []
    for box in sorted(detections, key=lambda row: -row[4]):
        predicted = list(map(float, box[:4]))
        record = {"kutu_xyxy": predicted, "yolo_guven": float(box[4]), "adaylar": [],
                  "kabul": False, "neden": None, "secilen": None}
        decisions.append(record)
        x0, y0, x1, y1 = predicted
        if not np.isfinite(box).all() or x1 <= x0 or y1 <= y0 or max(x1-x0, y1-y0) > 135:
            record["neden"] = "gecersiz_veya_asiri_buyuk_kutu"
            continue
        padding = min(38, max(14, .65*max(x1-x0, y1-y0)))
        allowed = bounds(predicted, padding, result.shape)
        left, top, right, bottom = bounds(predicted, padding+24, result.shape)
        if right-left < 40 or bottom-top < 40:
            record["neden"] = "goruntu_sinirinda_yetersiz_baglam"
            continue
        roi = np.s_[top:bottom, left:right]
        offset = np.array([left, top])
        tips = endpoints(result[roi], allowed, offset)
        record["uc_sayisi"] = len(tips)
        if not 2 <= len(tips) <= 28:
            record["neden"] = "yeterli_uc_yok" if len(tips) < 2 else "uc_belirsizligi"
            continue
        if labels is None:
            labels = cv2.connectedComponents(result.astype(np.uint8), connectivity=8)[1]
        ranked = []
        for first, second in combinations(tips, 2):
            proposals_for_pair = []
            for info, added in proposals(first, second, result[roi], labels[roi], photo[roi][..., 1],
                                         predicted, allowed, offset, parameters):
                record["adaylar"].append(info)
                if added is not None:
                    proposals_for_pair.append((info, added))
            if proposals_for_pair:
                # İlk iki yol hemen hemen aynı ekleme maskesiyse tek aday say.
                diverse = []
                for info, added in sorted(proposals_for_pair, key=lambda item: -item[0]["puan"]):
                    if not any(np.sum(added & other) / np.sum(added | other) >= .75 for _, other in diverse):
                        diverse.append((info, added))
                ranked.extend(diverse)
        ranked.sort(key=lambda item: -item[0]["puan"])
        if not ranked:
            record["neden"] = "guvenli_aday_yok"
        elif ranked[0][0]["puan"] < parameters.confidence:
            record["neden"] = "aday_puani_yetersiz"
        elif len(ranked) > 1 and ranked[0][0]["puan"]-ranked[1][0]["puan"] < parameters.ambiguity:
            record["neden"] = "benzer_guvenli_adaylar"
        else:
            selected, added = ranked[0]
            result[roi] |= added
            labels = None
            record.update(kabul=True, neden="guvenli_kopru", secilen=selected)
    return result, decisions
