"""λ=8 ağırlıklarını sabit bir permütasyonla kesi konumları arasında taşır."""

from collections import Counter
from math import fsum

import numpy as np


MAPPING_SEED = 42
SIZES = {"kucuk","orta","buyuk"}


def training_sites(annotations, archived):
    by_image = {row["goruntu"]:row for row in annotations}
    assert len(by_image)==len(annotations)==len(archived)
    assert {r["goruntu"] for r in archived}==by_image.keys()
    sites = {}
    for row in archived:
        image = by_image[row["goruntu"]]
        assert (image["bolum"],image["kaynak"],image.get("S"))==(row["bolum"],row["kaynak"],row["S"])
        if row["bolum"]=="train" and row["nesne_indeksi"] is not None:
            key = (image["kaynak"],*image["merkez_xy"])
            sites.setdefault(key,[]).append((image,row))
    for key,items in sites.items():
        if (len(items)!=3 or {image["boyut"] for image,_ in items}!=SIZES
                or len({(row["S"],row["ham_w"],row["egitim_w"],image["cap_piksel"]) for image,row in items})!=1):
            raise ValueError(f"Üç kopukluk boyutunun ağırlığı veya üstverisi uyuşmuyor: {key}")
    return sites


def build_mapping(annotations,archived,mean):
    sites = training_sites(annotations,archived)
    keys = sorted(sites)
    if len(keys)<2:
        raise ValueError("Permütasyon için en az iki eğitim kesi konumu gerekir.")
    rng = np.random.Generator(np.random.PCG64(MAPPING_SEED))
    indices = np.arange(len(keys))
    # Kendisine atanan konum varsa yalnız eşleme kimliğine bakarak yeniden çek.
    order = rng.permutation(indices)
    while np.any(order==indices):
        order = rng.permutation(indices)
    mapped, pairs = {},[]
    for target,source in zip(keys,(keys[i] for i in order),strict=True):
        image,old = sites[target][0]
        _,donor = sites[source][0]
        pairs.append({"alici_kaynak":target[0],"alici_x":target[1],"alici_y":target[2],
                      "verici_kaynak":source[0],"verici_x":source[1],"verici_y":source[2],
                      "gercek_S":old["S"],"gercek_cap_px":image["cap_piksel"],
                      "eski_ham_w":old["ham_w"],"eski_egitim_w":old["egitim_w"],
                      "yeni_ham_w":donor["ham_w"],"yeni_egitim_w":donor["egitim_w"]})
        for _,row in sites[target]:
            mapped[row["goruntu"]] = (donor["ham_w"],donor["egitim_w"])
    rows = []
    for old in archived:
        row = old.copy()
        if row["goruntu"] in mapped:
            row["ham_w"],row["egitim_w"] = mapped[row["goruntu"]]
            assert row["egitim_w"]==row["ham_w"]/mean
        elif row["nesne_indeksi"] is None:
            assert (row["ham_w"],row["egitim_w"])==(1.,1.)
        rows.append(row)
    validate_mapping(rows,archived,pairs,mean)
    return rows,pairs


def validate_mapping(rows,archived,pairs,mean):
    before = [r for r in archived if r["bolum"]=="train" and r["nesne_indeksi"] is not None]
    after = [r for r in rows if r["bolum"]=="train" and r["nesne_indeksi"] is not None]
    assert len(before)==len(after)==3*len(pairs)>0
    assert Counter((r["ham_w"],r["egitim_w"]) for r in before)==Counter((r["ham_w"],r["egitim_w"]) for r in after)
    assert all(r["egitim_w"]==r["ham_w"]/mean for r in after)
    assert abs(fsum(r["egitim_w"] for r in after)/len(after)-1)<1e-14
    for current,old in zip(rows,archived,strict=True):
        if old["bolum"]!="train" or old["nesne_indeksi"] is None:
            assert current==old
        else:
            assert all(current[key]==value for key,value in old.items() if key not in ("ham_w","egitim_w"))
