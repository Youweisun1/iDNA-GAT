import csv
import json
import statistics
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

import train
from data import TaskData


Folds = 5
Seed = 41
Target = train.Target


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    if Target not in train.Datasetfiles:
        raise ValueError(f"Unknown target: {Target}")

    train.Seed = Seed
    train.Affinityseed = Seed
    train.seed_all(Seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modification = Target.split("_", 1)[0]
    target_files = {
        name: filename for name, filename in train.Datasetfiles.items()
        if name.startswith(f"{modification}_")
    }
    tasks = {name: train.load_split_task(filename, name)
             for name, filename in target_files.items()}
    target = tasks[Target]
    auxiliary = sorted(name for name in tasks if name != Target)
    labels = target.labels[target.train]
    splitter = StratifiedKFold(n_splits=Folds, shuffle=True,
                               random_state=Seed)
    safe_target = Target.replace(" ", "_").replace(".", "")
    output = train.Root / "cross_validation" / f"{safe_target}_seed{Seed}"
    output.mkdir(parents=True, exist_ok=True)

    assignments = {}
    oof = {}
    fold_rows = []
    fold_details = []
    print(f"Target: {Target}")
    print(f"Outer split: train={len(target.train)} test={len(target.test)}")
    print("Five-fold subsets are used for cross-validation metrics only; "
          "training-loss patience selects the stopping epoch.")
    print(f"Cross-validation: stratified {Folds}-fold; seed {Seed}")

    for fold, (train_positions, held_out_positions) in enumerate(
            splitter.split(target.train, labels), start=1):
        fold_seed = Seed + fold - 1
        train.seed_all(fold_seed)
        train.Seed = fold_seed
        train.Affinityseed = fold_seed
        fold_train = target.train[train_positions]
        fold_test = target.train[held_out_positions]
        fold_target = TaskData(
            target.name, target.sequences, target.labels,
            fold_train, fold_test)
        fold_tasks = dict(tasks)
        fold_tasks[Target] = fold_target
        steps = train.batches_per_epoch(fold_target, train.Batch)
        print(f"\nFold {fold}/{Folds}: train={len(fold_train)} "
              f"held-out={len(fold_test)} batches/epoch={steps}")

        model = train.initialize_model(device, fold_seed)
        probe_model = train.initialize_model(device, fold_seed)
        affinity, probes = train.initialize_affinity(
            probe_model, fold_tasks, Target, auxiliary, train.Graphmode,
            steps, train.Batch, device, train.Initialcalibrations)
        del probe_model

        stage1_history, audits = train.dynamic_multi_task_stage(
            model, fold_tasks, Target, auxiliary, train.Graphmode,
            train.Dynamicepochs, steps, train.Batch, train.Multidomainlr,
            device, affinity, patience=train.Dynamicpatience)

        stage2_history = train.refinement_stage(
            model, fold_target, train.Graphmode, train.Refinementepochs,
            steps, train.Batch, train.Refinementlr, device,
            seed_offset=fold * 100, patience=train.Refinementpatience)

        fold_labels, fold_probabilities = train.predict(
            model, fold_target, fold_test, train.Graphmode, device)
        fold_metrics = train.scores(fold_labels, fold_probabilities)
        selected_auxiliary = [probe["selected_task"] for probe in probes]
        fold_rows.append({
            "fold": fold,
            "seed": fold_seed,
            "train_rows": len(fold_train),
            "train_positive": int(np.sum(target.labels[fold_train] == 1)),
            "train_negative": int(np.sum(target.labels[fold_train] == 0)),
            "fold_test_rows": len(fold_test),
            "fold_test_positive": int(np.sum(target.labels[fold_test] == 1)),
            "fold_test_negative": int(np.sum(target.labels[fold_test] == 0)),
            "selected_auxiliary_tasks": ";".join(selected_auxiliary),
            "stage1_stopping_epoch": stage1_history[-1]["epoch"],
            "stage2_stopping_epoch": stage2_history[-1]["epoch"],
            "stage1_auxiliary_update_fraction": float(np.mean([
                row["auxiliary_participation"] for row in stage1_history])),
            "stage1_auxiliary_gradient_ratio": float(np.mean([
                row["auxiliary_gradient_ratio"] for row in stage1_history])),
            **fold_metrics,
        })
        fold_details.append({
            "fold": fold,
            "initial_affinity_probes": probes,
            "affinity_audits": audits,
            "stage1_history": stage1_history,
            "stage2_history": stage2_history,
        })
        for index, probability in zip(fold_test, fold_probabilities):
            if int(index) in oof:
                raise RuntimeError(f"Duplicate out-of-fold row: {index}")
            oof[int(index)] = float(probability)
            assignments[int(index)] = fold
        print(f"Fold {fold} held-out AUC={fold_metrics['auc']:.4f} "
              f"AP={fold_metrics['auprc']:.4f} MCC={fold_metrics['mcc']:.4f}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if len(oof) != len(target.train):
        raise RuntimeError("Cross-validation did not assign every training row")
    ordered_indices = target.train
    oof_labels = target.labels[ordered_indices].copy()
    oof_probabilities = np.asarray([oof[int(i)] for i in ordered_indices])
    oof_folds = np.asarray([assignments[int(i)] for i in ordered_indices])
    sequences = ["".join("ACGT"[int(base)] for base in target.sequences[i])
                 for i in ordered_indices]
    oof_metrics = train.scores(oof_labels, oof_probabilities)

    write_rows(output / "fold_metrics.csv", fold_rows)
    assignment_rows = [
        {"sequence": sequence, "label": int(label), "fold": int(fold)}
        for sequence, label, fold in zip(sequences, oof_labels, oof_folds)
    ]
    write_rows(output / "fold_assignment.csv", assignment_rows)
    train.write_evaluation_outputs(
        output, Target, sequences, oof_labels, oof_probabilities, oof_folds)

    metric_names = ("auc", "auprc", "acc", "mcc", "f1", "sen", "spe")
    summary = {
        "target": Target,
        "folds": Folds,
        "seed": Seed,
        "outer_split": "provided train/test files; fixed test split excluded",
        "cross_validation_scope": "stratified folds within target training split",
        "fold_use": "held-out fold is evaluated after training; no separate validation split",
        "checkpoint_selection": "training-loss patience; no fold metrics used for selection",
        "auxiliary_weight_policy": {
            "maximum_update_fraction": train.MaxAuxiliaryParticipation,
            "participation_probability": (
                "maximum_update_fraction * (1 - estimated_conflict_rate)"),
            "maximum_weighted_auxiliary_to_target_gradient_norm": train.MaxAuxiliaryRatio,
        },
        "fold_metrics_mean_sd": {
            metric: {
                "mean": statistics.mean(row[metric] for row in fold_rows),
                "sd": statistics.stdev(row[metric] for row in fold_rows),
            }
            for metric in metric_names
        },
        "out_of_fold_metrics": oof_metrics,
        "folds_detail": fold_rows,
        "fixed_test_evaluated": False,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    (output / "training_details.json").write_text(
        json.dumps(fold_details, indent=2), encoding="utf-8")
    print("\nFive-fold mean AUC="
          f"{summary['fold_metrics_mean_sd']['auc']['mean']:.4f} "
          f"± {summary['fold_metrics_mean_sd']['auc']['sd']:.4f}")
    print(f"OOF AUC={oof_metrics['auc']:.4f} "
          f"AP={oof_metrics['auprc']:.4f} MCC={oof_metrics['mcc']:.4f}")
    print("Fixed outer 10% test set was not evaluated by this script.")
    print("Results:", output)


if __name__ == "__main__":
    main()
