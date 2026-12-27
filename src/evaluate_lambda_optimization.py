"""Dört YOLO26n checkpoint'ini ortak FIVES doğrulama protokolüyle karşılaştırır."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
from ultralytics import YOLO
from ultralytics.nn.tasks import torch_safe_load
from ultralytics.utils import YAML

from evaluate_baseline_yolo26 import FIXED_CONF, MIN_CONF, threshold_metrics
from evaluate_structural_yolo import PerObjectValidator
from generate_gaps import write_csv, write_json
from structural_yolo_loss import normalized_annotations
from train_baseline_yolo26 import DATA, INITIAL, OUTPUT as BASELINE, load_json, loss_rows, sha256
from train_structural_yolo import OUTPUT as STRUCTURAL

import matplotlib.pyplot as plt


OUTPUT = BASELINE.parent / "lambda_optimization"
STUDY = BASELINE.parent / "structural_yolo26_lambda"
CUTOFF = .32336
MODEL_RUNS = {
    "Standart": (BASELINE / "main", None),
    "λ=2": (STRUCTURAL / "main", STRUCTURAL),
    "λ=4": (STUDY / "lambda_4-2", STUDY / "lambda_4"),
    "λ=8": (STUDY / "lambda_8-2", STUDY / "lambda_8"),
}
METRIC_LABELS = {
    "map50": "mAP50", "map50_95": "mAP50–95", "precision": "Precision", "recall": "Recall",
    "f1": "F1", "weighted_recall": "Yapısal ağırlıklı Recall", "high_recall": "Yüksek önem Recall",
    "normal_recall": "Normal damar Recall", "branch_recall": "Dallanma yakını Recall",
}
COLORS = ("#5b6576", "#2a649f", "#0d7969", "#aa4c28")


def provenance(run, reference_args, reference_rows, initial_hash, *, seed=42, allow_resume=False):
    args = YAML.load(run / "args.yaml")
    differing = {key: [reference_args.get(key), args.get(key)] for key in reference_args.keys() | args.keys()
                 if reference_args.get(key) != args.get(key)}
    permitted = {"name", "project", "save_dir"}
    if args["seed"] == seed:
        permitted.add("seed")
    latest = run / "weights" / "last.pt"
    resumed = (allow_resume and isinstance(args.get("resume"), str)
               and Path(args["resume"]).resolve() == latest.resolve())
    if resumed:
        from train_structural_lambda import RESOLVED

        permitted.update({"model", "resume"})
        permitted.update(key for key, value in RESOLVED.items() if args.get(key) == value)
    if args["seed"] != seed or set(differing) - permitted:
        raise ValueError(f"Eğitim parametreleri farklı: {run}: {differing}")
    start_path = latest if resumed else INITIAL
    if Path(args["model"]).resolve() != start_path.resolve() or sha256(INITIAL) != initial_hash:
        raise ValueError(f"Başlangıç ağırlığı farklı: {run}")
    if Path(args["data"]).resolve() != (DATA / "data.yaml").resolve():
        raise ValueError(f"Veri dosyası farklı: {run}")
    rows = loss_rows(run)
    assert [r["epoch"] for r in rows] == list(range(1, 51))
    columns = [key for key in reference_rows[0] if key.startswith("lr/")]
    assert columns and all(a[k] == b[k] for a, b in zip(rows, reference_rows, strict=True) for k in columns)
    path = run / "weights" / "best.pt"
    checkpoint, _ = torch_safe_load(str(path))
    saved_args = checkpoint["train_args"]
    assert checkpoint["version"] == "8.4.228"
    assert (saved_args["optimizer"], saved_args["lr0"]) == ("AdamW", .002)
    allowed_paths = {INITIAL.resolve(), start_path.resolve()}
    assert Path(saved_args["model"]).resolve() in allowed_paths
    assert saved_args["seed"] == seed
    assert Path(saved_args["data"]).resolve() == (DATA / "data.yaml").resolve()
    best_fitness = checkpoint["train_metrics"]["fitness"]
    best = [row["epoch"] for row in rows if row["metrics/mAP50-95(B)"] == best_fitness]
    assert len(best) == 1 and best_fitness == max(row["metrics/mAP50-95(B)"] for row in rows)
    return rows, {
        "run": str(run.relative_to(BASELINE.parent.parent)),
        "best_sha256": sha256(path), "results_sha256": sha256(run / "results.csv"),
        "args_sha256": sha256(run / "args.yaml"), "epochs": len(rows), "best_epoch": int(best[0]),
        "best_training_map50_95": best_fitness, "training_seconds": rows[-1]["time"],
        "optimizer": saved_args["optimizer"], "initial_lr": saved_args["lr0"],
        "epoch_learning_rates_equal": True, "training_arg_differences": differing,
    }


def weight_distributions(records, reproduction):
    groups, values = [], {}
    for index, (model, (_, metadata)) in enumerate(MODEL_RUNS.items()):
        coefficient = (0, 2, 4, 8)[index]
        mean, expected = normalized_annotations(records, coefficient)
        if metadata:
            saved = load_json(metadata / "weights.json")
            if coefficient == 2:
                assert saved["train_positive_mean"] == mean and saved["records"] == expected
            else:
                spec = load_json(metadata / "experiment.json")
                assert spec["lambda"] == coefficient and spec["train_positive_mean"] == mean
                assert spec["initial_sha256"] == reproduction["initial_sha256"]
                assert spec["data_split_sha256"] == reproduction["data"]["ayrim_sha256"]
                assert spec["data_annotations_sha256"] == reproduction["data"]["etiket_manifest_sha256"]
                assert saved == expected
        for subset, eligible in (
            ("pozitif", [r for r in expected if r["bolum"] == "train" and r["nesne_indeksi"] == 0]),
            ("negatif", [r for r in expected if r["bolum"] == "train" and r["nesne_indeksi"] is None]),
        ):
            for key in ("ham_w", "egitim_w"):
                vector = np.array([r[key] for r in eligible])
                if subset == "pozitif":
                    values[model, key] = vector
                q = np.quantile(vector, [0, .25, .5, .75, 1])
                groups.append(dict(model=model, grup=subset, agirlik=key, n=len(vector),
                                   min=q[0], q1=q[1], medyan=q[2], q3=q[3], maks=q[4],
                                   ortalama=float(vector.mean()), std=float(vector.std())))
    return groups, values


def evaluate(run, key, positives, *, output=OUTPUT, checkpoint=None):
    holders = []

    def factory(*args, **kwargs):
        validator = PerObjectValidator(*args, **kwargs)
        holders.append(validator)
        return validator

    model = YOLO(str(checkpoint if checkpoint is not None else run / "weights" / "best.pt"))
    # Gerekirse etiketler bellekte taranır, mevcut veri önbelleği korunur.
    # Cache bulunmadığında Ultralytics'in bellek içi sürüm alanını da koru.
    def memory_cache(prefix, path, data, version):
        data["version"] = version

    with patch("ultralytics.data.dataset.save_dataset_cache_file", side_effect=memory_cache):
        metrics = model.val(validator=factory, data=str(DATA / "data.yaml"), split="val", imgsz=512,
                            device=0, batch=8, workers=2, conf=MIN_CONF, plots=False,
                            project=str(output / "validation"), name=key)
    validator = holders[0]
    assert validator.seen == 826 and validator.ground_truths == 708
    assert set(validator.matched) == set(positives)
    samples = np.asarray(validator.threshold_rows, dtype=float).reshape(-1, 2)
    result = threshold_metrics(samples[:, 0], samples[:, 1].astype(bool), len(positives), FIXED_CONF)
    assert result["tp"] == sum(validator.matched.values())
    groups = {
        "high": [name for name, row in positives.items() if row["S"] >= CUTOFF],
        "normal": [name for name, row in positives.items() if row["tur"] == "normal"],
        "branch": [name for name, row in positives.items() if row["tur"] == "dallanma_yakini"],
    }
    assert [len(names) for names in groups.values()] == [180, 354, 354]
    denominator = sum(1 + 2 * row["S"] for row in positives.values())
    numerator = sum(1 + 2 * row["S"] for name, row in positives.items() if validator.matched[name])
    result.update(map50=float(metrics.box.map50), map50_95=float(metrics.box.map),
                  weighted_recall=numerator / denominator, weighted_numerator=numerator,
                  weighted_denominator=denominator)
    for group, names in groups.items():
        tp = sum(validator.matched[name] for name in names)
        result.update({f"{group}_n": len(names), f"{group}_tp": tp, f"{group}_recall": tp / len(names)})
    return result, validator.matched


def save_plot(figure, name):
    figure.savefig(OUTPUT / name, dpi=215, facecolor="white")
    plt.close(figure)


def epoch_curve(history):
    fig, ax = plt.subplots(figsize=(9.3, 4.6), layout="constrained")
    for (model, records), color in zip(history.items(), COLORS, strict=True):
        scores = [100 * row["metrics/mAP50-95(B)"] for row in records]
        epochs = [row["epoch"] for row in records]
        best = int(np.argmax(scores))
        ax.plot(epochs, scores, color=color, label=f"{model} · en iyi epoch {int(epochs[best])}")
        ax.scatter(epochs[best], scores[best], color=color, s=33)
    ax.set(title="Eğitim sırasında doğrulama mAP50–95", xlabel="Epoch", ylabel="mAP50–95 (%)")
    ax.grid(alpha=.2)
    ax.legend()
    save_plot(fig, "epoch_map50_95.png")


def plots(rows, history, distributions):
    epoch_curve(history)
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7), layout="constrained")
    for row, split in zip(axes, ("train", "val"), strict=True):
        for ax, key in zip(row, ("box_loss", "cls_loss", "l1_loss"), strict=True):
            for (model, records), color in zip(history.items(), COLORS, strict=True):
                ax.plot([r["epoch"] for r in records], [r[f"{split}/{key}"] for r in records],
                        color=color, label=model)
            ax.set(title=f"{'Eğitim' if split == 'train' else 'Doğrulama'} · {key}", xlabel="Epoch")
            ax.grid(alpha=.2)
    axes[1, 2].legend()
    fig.suptitle("YOLO26n · Eğitim ve doğrulama kayıpları")
    save_plot(fig, "egitim_kayiplari.png")
    for key, title, filename in (
        ("map50_95", "Ortak doğrulamada mAP50–95", "map50_95.png"),
        ("weighted_recall", "Yapısal ağırlıklı Recall · güven 0,25", "agirlikli_recall.png"),
    ):
        fig, ax = plt.subplots(figsize=(8.1, 4.3), layout="constrained")
        vals = [100 * row[key] for row in rows]
        ax.scatter(vals, range(len(vals)), s=80, color=COLORS, zorder=3)
        ax.set_yticks(range(len(vals)), [row["model"] for row in rows])
        ax.invert_yaxis()
        ax.axvline(vals[0], ls="--", color=COLORS[0], alpha=.7)
        pad = max(.15, (max(vals) - min(vals)) * .3)
        ax.set_xlim(min(vals) - pad, max(vals) + 2 * pad)
        for y, value in enumerate(vals):
            ax.annotate(f"{value:.3f}".replace(".", ","), (value, y), xytext=(10, 0),
                        textcoords="offset points", va="center")
        ax.set(title=title, xlabel="Yüzde")
        ax.grid(axis="x", alpha=.22)
        save_plot(fig, filename)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    for ax, key, title in zip(axes, ("ham_w", "egitim_w"),
                             ("Ham ağırlık", "Efektif eğitim ağırlığı"), strict=True):
        vals = [distributions[model, key] for model in MODEL_RUNS]
        boxes = ax.boxplot(vals, tick_labels=list(MODEL_RUNS), patch_artist=True, showfliers=False)
        for patch_artist, color in zip(boxes["boxes"], COLORS, strict=True):
            patch_artist.set_facecolor(color)
            patch_artist.set_alpha(.5)
        ax.set_title(title)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("2.880 pozitif eğitim örneğinin ağırlık dağılımı")
    save_plot(fig, "agirlik_dagilimi.png")


def write_report(rows, differences, weights):
    best = max(rows, key=lambda r: r["map50_95"])
    best_f1 = max(rows, key=lambda r: r["f1"])
    strongest_weighted = max(rows, key=lambda r: r["weighted_recall"])
    runner_up = sorted(rows, key=lambda r: r["map50_95"], reverse=True)[1]
    text = [
        "# Yapısal ağırlık optimizasyonu", "",
        f"Ortak son doğrulamada en yüksek mAP50–95, **{best['model']}** modelinde "
        f"**{best['map50_95']:.5f}** olarak ölçüldü.", "",
        f"İkinci sıradaki {runner_up['model']} ile fark "
        f"{100 * (best['map50_95'] - runner_up['map50_95']):.3f} yüzde puandır. "
        f"Sabit eşikte en yüksek F1 {best_f1['model']}, en yüksek yapısal ağırlıklı "
        f"Recall {strongest_weighted['model']} modelindedir. Sonuçlar tek kaynak ayrımı ve tek seed içindir.", "",
        "Dört kayıt 50 ardışık epoch içerir. Eğitim ayarları ve epoch bazındaki öğrenme oranları "
        "çıktı yolu dışında aynıdır. Kayıtlar aynı COCO dosyasını ve veri ayrımını gösterir. "
        "λ=4 ile λ=8 checkpoint’leri sonekli dizinlerde, deney ve ağırlık kayıtları soneksiz dizinlerdedir.", "",
        "826 doğrulama parçasında 708 gerçek kopukluk vardır. Bunların 180’i S ≥ 0,32336, "
        "354’ü normal ve 354’ü dallanma yakınıdır. Precision, Recall ve F1 için güven 0,25 ve "
        "IoU 0,50 kullanıldı. mAP standart Ultralytics protokolüyle ölçüldü. "
        "Yapısal ağırlıklı Recall ortak ham w = 1 + 2S ile hesaplandı. Süreler results.csv "
        "dosyasındaki son epoch zaman damgalarıdır.", "",
        "| Ölçüt | Standart | λ=2 | λ=4 | λ=8 |", "|---|---:|---:|---:|---:|",
    ]
    for key, name in METRIC_LABELS.items():
        text.append(f"| {name} | " + " | ".join(f"{100 * r[key]:.3f}%" for r in rows) + " |")
    for key, label in (("tp", "Doğru tespit"), ("fp", "Yanlış pozitif"), ("fn", "Kaçırılan"),
                       ("best_epoch", "En iyi epoch"), ("training_seconds", "Eğitim süresi (s)")):
        text.append(f"| {label} | " + " | ".join(str(r[key]) for r in rows) + " |")
    if all(row["high_tp"] == row["high_n"] for row in rows):
        text.extend(["", "Dört model de yüksek önem grubundaki 180 kopukluğun tamamını tespit etti."])
    text.extend(["", "## Standart modele göre farklar", "",
                 "| Ölçüt · yüzde puan | λ=2 | λ=4 | λ=8 |", "|---|---:|---:|---:|"])
    for key, name in METRIC_LABELS.items():
        text.append(f"| {name} | " + " | ".join(f"{r[key]:+.3f}" for r in differences[1:]) + " |")
    text.extend(["", "## Pozitif eğitim ağırlıkları", "",
                 "| Model | Ham min / medyan / maks | Efektif min / medyan / maks |",
                 "|---|---:|---:|"])
    for model in MODEL_RUNS:
        own = [r for r in weights if r["model"] == model and r["grup"] == "pozitif"]
        text.append(f"| {model} | " + " | ".join(
            " / ".join(f"{r[key]:.4f}" for key in ("min", "medyan", "maks")) for r in own) + " |")
    text.extend(["", "Negatif eğitim örneklerinde ağırlık 1’dir. Standart eğitim tüm örneklere "
                 "etkin ağırlık 1 uygular. Eğitim sırasındaki seçim puanı ile ayrı son doğrulama "
                 "ölçümleri ayrı saklandı.", "", "Resmî FIVES test kümesi bu değerlendirmeye dahil edilmedi.", ""])
    (OUTPUT / "rapor.md").write_text("\n".join(text), encoding="utf-8")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    reproduction = load_json(BASELINE / "reproduction.json")
    assert sha256(INITIAL) == reproduction["initial_sha256"]
    assert sha256(DATA / "data.yaml") == reproduction["data_yaml_sha256"]
    assert sha256(DATA / "source_split.json") == reproduction["data"]["ayrim_sha256"]
    assert sha256(DATA / "annotations.json") == reproduction["data"]["etiket_manifest_sha256"]
    records = load_json(DATA / "annotations.json")
    positives = {row["goruntu"]: row for row in records if row["bolum"] == "val" and row["kutu_xyxy"] is not None}
    assert sum(row["bolum"] == "val" for row in records) == 826
    reference_args = YAML.load(BASELINE / "main" / "args.yaml")
    reference_rows = loss_rows(BASELINE / "main")
    history, audit = {}, {}
    for name, (run, _) in MODEL_RUNS.items():
        history[name], audit[name] = provenance(run, reference_args, reference_rows, reproduction["initial_sha256"])
    weights, distributions = weight_distributions(records, reproduction)
    results = []
    pairs = {name: {"goruntu": name, "kaynak": row["kaynak"], "tur": row["tur"], "S": row["S"],
                    "ortak_ham_w": 1 + 2 * row["S"], "yuksek_onem": row["S"] >= CUTOFF}
             for name, row in positives.items()}
    for index, (name, (run, _)) in enumerate(MODEL_RUNS.items()):
        metrics, matched = evaluate(run, f"model_{index}", positives)
        for image, detected in matched.items():
            pairs[image][name] = detected
        results.append({"model": name, **metrics, **{k: audit[name][k] for k in ("best_epoch", "training_seconds")}})
    differences = [{"model": row["model"], **{k: 100 * (row[k] - results[0][k]) for k in METRIC_LABELS}}
                   for row in results]
    write_csv(OUTPUT / "performans.csv", results, list(results[0]))
    write_csv(OUTPUT / "yuzde_puan_farklari.csv", differences, list(differences[0]))
    write_csv(OUTPUT / "agirlik_dagilimi.csv", weights, list(weights[0]))
    pair_rows = list(pairs.values())
    write_csv(OUTPUT / "nesne_tespitleri.csv", pair_rows, list(pair_rows[0]))
    write_json(OUTPUT / "sonuclar.json", {
        "models": results, "difference_pp": differences, "weight_distribution": weights,
        "audit": audit, "high_cutoff": CUTOFF, "validation_images": 826, "validation_objects": 708,
        "initial_sha256": reproduction["initial_sha256"], "data_split_sha256": reproduction["data"]["ayrim_sha256"],
        "data_annotation_sha256": reproduction["data"]["etiket_manifest_sha256"],
    })
    plots(results, history, distributions)
    write_report(results, differences, weights)
    print(f"Doğrulama tamamlandı · {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
