"""Ultralytics 8.4.228 için eşleştirme sonrası yapısal kayıp ağırlığı."""

import math
from pathlib import Path

import numpy as np
import torch
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss
from ultralytics.utils.tal import make_anchors

from prepare_yolo_gap_pilot import yolo_box


WEIGHT_KEY = "structural_image_weight"


def normalized_annotations(records, lambda_value=2.0):
    if not math.isfinite(lambda_value) or lambda_value < 0:
        raise ValueError("Lambda sonlu ve sıfırdan küçük olmayan bir sayı olmalı.")
    positives = [row for row in records if row["kutu_xyxy"] is not None]
    for row in positives:
        components = [row["baglanti"][key]["oran"] for key in ("yerel_64", "yerel_128", "yerel_256", "global")]
        if any(value is None or not 0 <= value <= 1 for value in components):
            raise ValueError(f"Tanımsız veya geçersiz önem ölçümü: {row['goruntu']}")
        score = sum(components) / 4
        if not np.isclose(row["S"], score, rtol=0, atol=1e-12) or not np.isclose(
            row["w"], 1 + 2 * score, rtol=0, atol=1e-12
        ):
            raise ValueError(f"Önem formülüyle uyuşmayan kayıt: {row['goruntu']}")
    # Veri manifestindeki w, lambda=2 için orijinal değerdir. Eski hesap yolu aynı kalır.
    raw_weights = {
        row["goruntu"]: float(row["w"] if lambda_value == 2 else 1 + lambda_value * row["S"])
        for row in positives
    }
    train_weights = [raw_weights[row["goruntu"]] for row in positives if row["bolum"] == "train"]
    if not train_weights:
        raise ValueError("Eğitim pozitifleri bulunamadı.")
    mean = float(np.mean(train_weights))
    if not np.isfinite(mean) or not 1 <= mean <= 1 + lambda_value:
        raise ValueError("Eğitim pozitiflerinin ağırlık ortalaması geçersiz.")
    output = []
    for row in records:
        positive = row["kutu_xyxy"] is not None
        training = row["bolum"] == "train"
        raw = raw_weights[row["goruntu"]] if positive else 1.0
        output.append({
            "goruntu": row["goruntu"], "bolum": row["bolum"], "etiket": row["etiket"],
            "kaynak": row["kaynak"], "nesne_indeksi": 0 if positive else None,
            "S": row.get("S"), "ham_w": raw, "egitim_w": raw / mean if positive and training else 1.0,
            "etiket_xyxy": row["kutu_xyxy"],
        })
    return mean, output


class TargetWeights:
    """Bu veri setinde her pozitif görüntüde tam bir etiket vardır."""

    def __init__(self, root, rows):
        self.root = root.resolve()
        self.rows = {}
        for row in rows:
            image = (root / row["goruntu"]).resolve()
            label = root / row["etiket"]
            if image in self.rows or not image.is_file():
                raise ValueError(f"Yinelenmiş veya eksik görüntü: {image}")
            if row["bolum"] not in {"train", "val"}:
                raise ValueError(f"Geçersiz bölüm: {image}")
            tokens = label.read_text(encoding="ascii").split()
            if row["nesne_indeksi"] is None:
                if tokens or row["egitim_w"] != 1:
                    raise ValueError(f"Negatif kayıt uyuşmuyor: {label}")
            elif len(tokens) != 5 or tokens[0] != "0" or not np.allclose(
                [float(value) for value in tokens[1:]], yolo_box(row["etiket_xyxy"]), rtol=0, atol=1e-8
            ):
                raise ValueError(f"Etiket ile ağırlık kaydı uyuşmuyor: {label}")
            self.rows[image] = row

    def for_batch(self, batch):
        records = [self.rows[Path(path).resolve()] for path in batch["im_file"]]
        counts = torch.bincount(batch["batch_idx"].reshape(-1).long(), minlength=len(records)).tolist()
        expected = [int(row["nesne_indeksi"] is not None) for row in records]
        if counts != expected or any(row["bolum"] != "train" for row in records):
            raise ValueError("Eğitim batch'inde görüntü ile tekil nesne/ağırlık eşleşmesi bozuldu.")
        return torch.tensor([row["egitim_w"] for row in records], dtype=torch.float32)


class StructuralDetectionLoss(v8DetectionLoss):
    """Standart eşleştirici, hedef puanları ve normalizasyonu korur."""

    def get_assigned_targets_and_loss(self, preds, batch, **assign_kwargs):
        if WEIGHT_KEY not in batch:
            return super().get_assigned_targets_and_loss(preds, batch, **assign_kwargs)

        loss = torch.zeros(3, device=self.device)
        pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()
        pred_scores = preds["scores"].permute(0, 2, 1).contiguous()
        anchor_points, strides = make_anchors(preds["feats"], self.stride, 0.5)
        dtype = pred_scores.dtype
        image_size = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), pred_scores.shape[0], image_size[[1, 0, 1, 0]])
        gt_labels, gt_boxes = targets.split((1, 4), dim=2)
        mask_gt = gt_boxes.sum(dim=2, keepdim=True).gt_(0)
        pred_boxes = self.bbox_decode(anchor_points, pred_distri)
        _, target_boxes, target_scores, foreground, target_index = self.assigner(
            pred_scores.detach().sigmoid(), (pred_boxes.detach() * strides).type(gt_boxes.dtype),
            anchor_points * strides, gt_labels, gt_boxes, mask_gt, **assign_kwargs,
        )
        denominator = target_scores.sum().clamp_(min=1)
        weights = batch[WEIGHT_KEY].reshape(-1, 1, 1)

        # Bir görüntüde en çok bir GT var. Pozitif sınıf konumu, TAL puanı sıfırın üstündeki kanaldır.
        bce = self.bce(pred_scores, target_scores.to(dtype))
        if self.class_weights is not None:
            bce *= self.class_weights
        multiplier = torch.where((target_scores > 0) & foreground[..., None], weights, 1.0)
        loss[1] = (bce * multiplier).sum() / denominator

        # BboxLoss foreground ağırlığını puanların toplamından alır. Yalnız bu kopyayı ölçekle.
        loss[0], loss[2] = self.bbox_loss(
            pred_distri, pred_boxes, anchor_points, target_boxes / strides,
            target_scores * weights, denominator, foreground, image_size, strides,
        )
        loss[0].mul_(self.hyp.box)
        loss[1].mul_(self.hyp.cls)
        loss[2].mul_(self.hyp.dfl)
        return ((foreground, target_index, target_boxes, anchor_points, strides),
                loss, dict(zip(self.loss_names, loss.detach())))


def install_training_criterion(model):
    """Mimariyi standart tutarak yalnızca öğrenen kopyanın ölçütünü değiştirir."""
    head = model.model[-1]
    if head.reg_max != 1 or not getattr(head, "one2one_cv2", None):
        raise ValueError("Beklenen iki başlıklı YOLO26n, reg_max=1 mimarisi bulunamadı.")
    model.criterion = E2ELoss(model, loss_fn=StructuralDetectionLoss)
    return model.criterion


class StructuralTrainer(DetectionTrainer):
    """Ağırlığı dönüşümler tamamlanınca dosya kimliği üzerinden bağlar."""

    def __init__(self, *args, target_weights, **kwargs):
        self.target_weights = target_weights
        super().__init__(*args, **kwargs)

    def resume_training(self, ckpt):
        super().resume_training(ckpt)
        if self.resume and ckpt is not None:
            # Ultralytics devam ederken standart E2ELoss kurar. Başlık zamanlamasını
            # standart geri yükleme adımından al, yalnızca iki başlığın kaybını değiştir.
            restored = self.model.criterion
            criterion = install_training_criterion(self.model)
            criterion.updates = restored.updates
            criterion.o2m = restored.o2m
            criterion.o2o = restored.o2o

    def preprocess_batch(self, batch):
        batch[WEIGHT_KEY] = self.target_weights.for_batch(batch)
        batch = super().preprocess_batch(batch)
        if getattr(self.model, "criterion", None) is None:
            # EMA bu noktada oluşturulmuştur. EMA'nın val ölçütü ve checkpoint sınıfı standarttır.
            install_training_criterion(self.model)
        if not isinstance(self.model.criterion.one2one, StructuralDetectionLoss):
            raise RuntimeError("Öğrenen model için yapısal kayıp kurulamadı.")
        return batch
