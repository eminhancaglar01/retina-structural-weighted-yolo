"""Onarım kutularını açık koordinat sistemleri arasında taşır."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TileGeometry:
    tile_hw: tuple[int, int]
    ratio_yx: tuple[float, float]
    pad_xy: tuple[float, float]

    @classmethod
    def from_validator(cls, batch):
        ratio, pad = batch["ratio_pad"]
        return cls(tuple(batch["ori_shape"]),tuple(ratio),tuple(pad))


def _coordinates(boxes):
    array = np.asarray(boxes,dtype=float)
    if not array.size:
        return np.empty((0,5),dtype=float)
    if array.ndim!=2 or array.shape[1]!=5 or not np.isfinite(array).all():
        raise ValueError("Kutular beş sonlu xyxy/güven değerinden oluşmalı.")
    return array.copy()


def _clip(array, shape):
    height,width = shape
    array[:,:4] = np.clip(array[:,:4],0,[width,height,width,height])
    return array


def network_to_tile(boxes, geometry):
    """Ağ tensöründeki kutularda LetterBox ölçeğini ve sol/üst dolgusunu geri alır."""
    array = _coordinates(boxes)
    sy,sx = geometry.ratio_yx
    if not np.isfinite([sy,sx]).all() or min(sy,sx)<=0:
        raise ValueError("Ölçek pozitif ve sonlu olmalı.")
    array[:,:4] = (array[:,:4]-np.tile(geometry.pad_xy,2))/[sx,sy,sx,sy]
    return _clip(array,geometry.tile_hw).tolist()


def tile_to_mask(boxes, origin_xy, tile_hw, mask_hw):
    """Özgün parça koordinatlarına yalnızca parça başlangıcını ekler."""
    x,y = origin_xy
    h,w = tile_hw
    full_h,full_w = mask_hw
    if h<=0 or w<=0 or min(x,y)<0 or x+w>full_w or y+h>full_h:
        raise ValueError("Parça tam maske sınırlarının dışında.")
    array = _clip(_coordinates(boxes),tile_hw)
    array[:,:4] += [x,y,x,y]
    return array.tolist()
