"""Mevcut yapısal kayıp için damar çapına duyarlı tek nesne ağırlıkları."""

import math

import numpy as np

from structural_yolo_loss import normalized_annotations


def diameter_factor(diameter_px):
    if isinstance(diameter_px,bool) or not isinstance(diameter_px,(int,float)) or not math.isfinite(diameter_px) or diameter_px<=0:
        raise ValueError("Pozitif parçanın damar çapı sonlu ve sıfırdan büyük olmalı.")
    return min(1.,max(0.,(12.-diameter_px)/5.))


def is_thin(diameter_px):
    """Hata analizindeki 7–<12 piksel bandını korur."""
    return 7. <= diameter_px < 12.


def diameter_annotations(records, lambda_value, *, use_diameter=True):
    # Yapısal S ve geçmiş ham w doğrulamaları, mevcut kod yolundan geçer.
    _, structural = normalized_annotations(records,lambda_value)
    rows = []
    for record,base in zip(records,structural,strict=True):
        positive = base["nesne_indeksi"] is not None
        diameter = record.get("cap_piksel") if positive else None
        d = diameter_factor(diameter) if positive else None
        raw = base["ham_w"]*(1+d if use_diameter and positive else 1.)
        rows.append({**base,"cap_piksel":diameter,"D":d,"ham_w":raw})
    mean = float(np.mean([r["ham_w"] for r in rows if r["bolum"]=="train" and r["nesne_indeksi"] is not None]))
    for row in rows:
        row["egitim_w"] = row["ham_w"]/mean if row["bolum"]=="train" and row["nesne_indeksi"] is not None else 1.
    return mean,rows
