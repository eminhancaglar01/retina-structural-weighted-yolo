"""Seed 42/43/44 için ortak doğrulama ve seed eşleştirmeli özet."""

import argparse
from statistics import mean, stdev

from evaluate_baseline_yolo26 import FIXED_CONF, IOU
from evaluate_lambda_optimization import OUTPUT as OPTIMIZATION, evaluate, provenance
from generate_gaps import write_csv, write_json
from train_baseline_yolo26 import DATA, OUTPUT as BASELINE, load_json, loss_rows
from train_repeat_experiments import MODELS, OUTPUT, SEEDS, run_path, training_plan
from train_structural_yolo import experiment_inputs


METRICS = ("map50", "map50_95", "precision", "recall", "f1", "weighted_recall")
ALL_SEEDS = (42, *SEEDS)


def aggregate(rows):
    index = {(row["model"], row["seed"]): row for row in rows}
    expected = {(model, seed) for model in MODELS for seed in ALL_SEEDS}
    if len(rows) != len(expected) or set(index) != expected:
        raise ValueError("Özet için iki modelin de seed 42, 43 ve 44 sonuçları gerekir.")
    summaries, deltas, delta_summary = [], [], []
    for key in METRICS:
        for model in MODELS:
            values = [index[model, seed][key] for seed in ALL_SEEDS]
            summaries.append({"model": model, "metric": key, "n": len(values),
                              "mean": mean(values), "sample_std": stdev(values)})
        differences = []
        for seed in ALL_SEEDS:
            standard = index["standart", seed][key]
            weighted = index["lambda_8", seed][key]
            difference_pp = (weighted - standard) * 100
            differences.append(difference_pp)
            deltas.append({"seed": seed, "metric": key, "standart": standard,
                           "lambda_8": weighted, "difference_pp": difference_pp})
        delta_summary.append({"metric": key, "n": len(differences),
                              "mean_difference_pp": mean(differences), "sample_std_pp": stdev(differences)})
    return summaries, deltas, delta_summary


def get_seed_42(reproduction, baseline_args, reference_rows):
    # Önceki ortak değerlendirmeyi checkpoint özeti ve protokol değerleriyle doğrula.
    from evaluate_lambda_optimization import MODEL_RUNS

    prior = load_json(OPTIMIZATION / "sonuclar.json")
    assert prior["initial_sha256"] == reproduction["initial_sha256"]
    assert prior["data_split_sha256"] == reproduction["data"]["ayrim_sha256"]
    assert prior["data_annotation_sha256"] == reproduction["data"]["etiket_manifest_sha256"]
    assert (prior["validation_images"], prior["validation_objects"]) == (826, 708)
    previous_metrics = {row["model"]: row for row in prior["models"]}
    runs = []
    for model, name in MODELS.items():
        run = MODEL_RUNS[name][0]
        _, audit = provenance(run, baseline_args, reference_rows, reproduction["initial_sha256"])
        assert audit["best_sha256"] == prior["audit"][name]["best_sha256"]
        assert audit["results_sha256"] == prior["audit"][name]["results_sha256"]
        row = previous_metrics[name]
        assert row["confidence"] == FIXED_CONF and row["iou"] == IOU
        runs.append({"model": model, "seed": 42, **{key: row[key] for key in METRICS}})
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true", help="Dört tamamlanmış tekrarı doğrulama bölümünde değerlendir.")
    args = parser.parse_args()
    reproduction, baseline_args = experiment_inputs()
    reference_rows = loss_rows(BASELINE / "main")
    results = get_seed_42(reproduction, baseline_args, reference_rows)
    ready = []
    missing = []
    audit = {}
    for model in MODELS:
        for seed in SEEDS:
            run = run_path(model, seed)
            if not all((run / file).is_file() for file in ("experiment.json", "args.yaml", "results.csv", "weights/best.pt")):
                missing.append(f"{model}/seed_{seed}")
                continue
            assert load_json(run / "experiment.json") == training_plan(model, seed, baseline_args, reproduction)
            history = loss_rows(run)
            if len(history) < 50:
                missing.append(f"{model}/seed_{seed} ({len(history)}/50 epoch)")
                continue
            _, facts = provenance(run, baseline_args, reference_rows, reproduction["initial_sha256"],
                                  seed=seed, allow_resume=True)
            audit[f"{model}/seed_{seed}"] = facts
            ready.append((model, seed, run))
    print("Seed 42 kayıtları doğrulandı.")
    if missing:
        print("Eksik veya tamamlanmamış koşular · " + ", ".join(missing))
        if args.evaluate:
            raise SystemExit("Değerlendirme için dört tekrarın da tamamlanması gerekiyor.")
    if not args.evaluate:
        print(f"Tamamlanmış tekrar sayısı · {len(ready)}/4")
        return

    records = load_json(DATA / "annotations.json")
    positives = {row["goruntu"]: row for row in records if row["bolum"] == "val" and row["kutu_xyxy"] is not None}
    destination = OUTPUT / "evaluation"
    for model, seed, run in ready:
        metrics, _ = evaluate(run, f"{model}_seed_{seed}", positives, output=destination)
        results.append({"model": model, "seed": seed, **{key: metrics[key] for key in METRICS}})
    summaries, deltas, paired_summary = aggregate(results)
    destination.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("by_seed.csv", results), ("summary.csv", summaries),
                           ("paired_differences.csv", deltas), ("paired_summary.csv", paired_summary)):
        write_csv(destination / filename, rows, list(rows[0]))
    write_json(destination / "report.json", {
        "seeds": ALL_SEEDS, "sample_std_ddof": 1, "validation_images": 826, "validation_objects": 708,
        "confidence": FIXED_CONF, "iou": IOU, "common_weight": "1 + 2S",
        "paired_direction": "lambda_8 - standart", "by_seed": results, "summary": summaries,
        "paired_differences": deltas, "paired_summary": paired_summary, "training_audit": audit,
    })
    print(f"Tekrar deneyleri özeti · {destination}")


if __name__ == "__main__":
    main()
