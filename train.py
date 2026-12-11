import csv
import json
import math
import random
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             roc_auc_score)
from torch.nn import functional as F

from data import (TaskData, encode_sequences, prepare_batch, read_seq_label)
from model import IDNAGAT


Target = "6mA_R. chinensis"
Checkpoint = ""
Checkpointgraphmode = "local_pair"
Graphmode = "multiscale"
Seed = 41
Splitseed = 2
Affinityseed = Seed
Dynamicepochs = 50
Multidomainepochs = Dynamicepochs
Refinementepochs = 20
Dynamicpatience = 3
Refinementpatience = 3
MinDelta = 1e-4
Initialcalibrations = 3
Auditwindow = 5
Selectionepochs = 30
Batch = 64
Multidomainlr = 0.001
Refinementlr = 0.0001
Tripletweight = 1.0
Auxiliaryweight = 0.5
MaxAuxiliaryParticipation = 0.5
MaxAuxiliaryRatio = 0.5
Useprojection = False
Smoke = False


Root = Path(__file__).resolve().parent
Datafolder = Root / "data"
Splitfolder = Root / "Split"
Datasetfiles = {
    "4mC_C. equisetifolia": "4mC_C.equisetifolia.xlsx",
    "4mC_F. vesca": "4mC_F.vesca.xlsx",
    "4mC_S. cerevisiae": "4mC_S.cerevisiae.xlsx",
    "4mC_Tolypocladium": "4mC_Tolypocladium.xlsx",
    "5hmC_H. sapiens": "5hmC_H.sapiens.xlsx",
    "5hmC_M. musculus": "5hmC_M.musculus.xlsx",
    "6mA_A. thaliana": "6mA_A.thaliana.xlsx",
    "6mA_C. elegans": "6mA_C.elegans.xlsx",
    "6mA_C. equisetifolia": "6mA_C.equisetifolia.xlsx",
    "6mA_D. melanogaster": "6mA_D.melanogaster.xlsx",
    "6mA_F. vesca": "6mA_F.vesca.xlsx",
    "6mA_H. sapiens": "6mA_H.sapiens.xlsx",
    "6mA_R. chinensis": "6mA_R.chinensis.xlsx",
    "6mA_S. cerevisiae": "6mA_S.cerevisiae.xlsx",
    "6mA_T. thermophile": "6mA_T.thermophile.xlsx",
    "6mA_Tolypocladium": "6mA_Tolypocladium.xlsx",
    "6mA_Xoc. BLS256": "6mA_Xoc BLS256.xlsx",
}


def load_split_task(filename, name):
    sequences, labels = read_seq_label(Datafolder / filename)
    encoded = encode_sequences(sequences)
    lookup = defaultdict(deque)
    for index, (sequence, label) in enumerate(zip(sequences, labels)):
        lookup[(sequence.upper().strip(), int(label))].append(index)

    indices = {}
    split_file = Path(filename).with_suffix(".csv").name
    for split in ("train", "test"):
        with (Splitfolder / split / split_file).open(
                newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        selected = []
        for row in rows:
            key = (row["sequence"].upper().strip(), int(row["label"]))
            if not lookup[key]:
                raise ValueError(f"Split row not found in source data: {split_file}")
            selected.append(lookup[key].popleft())
        indices[split] = np.asarray(selected, dtype=np.int64)

    if any(lookup.values()):
        raise ValueError(f"Split files omit rows from source data: {split_file}")
    if np.intersect1d(indices["train"], indices["test"]).size:
        raise ValueError(f"Train/test overlap detected: {split_file}")
    if len(indices["train"]) + len(indices["test"]) != len(labels):
        raise ValueError(f"Split row count mismatch: {split_file}")
    return TaskData(name, encoded, labels, indices["train"], indices["test"])


def write_evaluation_outputs(folder, dataset, sequences, labels, probabilities,
                             folds=None):
    folder = Path(folder)
    prediction_folder = folder / "Prediction"
    matrix_folder = folder / "Confusion_matrices"
    prediction_folder.mkdir(parents=True, exist_ok=True)
    matrix_folder.mkdir(parents=True, exist_ok=True)
    safe_name = dataset.replace(" ", "_").replace(".", "").replace("/", "_")
    predicted = (probabilities >= 0.5).astype(np.int64)
    prediction_path = prediction_folder / f"{safe_name}_predictions.csv"
    with prediction_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        header = ["sequence", "label", "probability", "prediction"]
        if folds is not None:
            header.append("fold")
        writer.writerow(header)
        for index, (sequence, label, probability, prediction) in enumerate(zip(
                sequences, labels, probabilities, predicted)):
            row = [sequence, int(label), f"{probability:.10f}", int(prediction)]
            if folds is not None:
                row.append(int(folds[index]))
            writer.writerow(row)

    tn, fp, fn, tp = confusion_matrix(
        labels, predicted, labels=[0, 1]).ravel()
    matrix_path = matrix_folder / f"{safe_name}_confusion_matrix.csv"
    with matrix_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("", "Predicted negative", "Predicted positive"))
        writer.writerow(("True negative", int(tn), int(fp)))
        writer.writerow(("True positive", int(fn), int(tp)))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(4.2, 3.6))
    image = axis.imshow([[tn, fp], [fn, tp]], cmap="Blues")
    axis.set_xticks((0, 1), labels=("Negative", "Positive"))
    axis.set_yticks((0, 1), labels=("Negative", "Positive"))
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title(dataset)
    for row, values in enumerate(((tn, fp), (fn, tp))):
        for column, value in enumerate(values):
            axis.text(column, row, str(value), ha="center", va="center",
                      color="white" if value > max(tn, fp, fn, tp) / 2 else "black")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(matrix_folder / f"{safe_name}_confusion_matrix.png",
                   dpi=300, bbox_inches="tight")
    plt.close(figure)
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def initialize_model(device, seed):
    devices = list(range(torch.cuda.device_count())) if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        model = IDNAGAT().to(device)
    return model


class BalancedSampler:
    def __init__(self, task, batch, rng):
        self.rng = rng
        self.sizes = (batch // 2, batch - batch // 2)
        self.pools = [task.train[task.labels[task.train] == label].copy()
                      for label in (0, 1)]
        self.offsets = [len(pool) for pool in self.pools]

    def _take(self, label, count):
        selected = []
        while count:
            pool = self.pools[label]
            if self.offsets[label] == len(pool):
                self.rng.shuffle(pool)
                self.offsets[label] = 0
            size = min(count, len(pool) - self.offsets[label])
            start = self.offsets[label]
            selected.append(pool[start:start + size].copy())
            self.offsets[label] += size
            count -= size
        return np.concatenate(selected)

    def next(self):
        indices = np.concatenate([
            self._take(label, size) for label, size in enumerate(self.sizes)
        ])
        self.rng.shuffle(indices)
        return indices


def batches_per_epoch(task, batch):
    sizes = (batch // 2, batch - batch // 2)
    counts = [np.count_nonzero(task.labels[task.train] == label) for label in (0, 1)]
    return max(math.ceil(count / size) for count, size in zip(counts, sizes))


def task_schedule(auxiliary, steps, offset=0):
    if not auxiliary:
        raise ValueError("At least one auxiliary task is required")
    return [auxiliary[(offset + step) % len(auxiliary)]
            for step in range(steps)]


def scores(labels, probabilities):
    predicted = probabilities >= 0.5
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "auc": float(roc_auc_score(labels, probabilities)),
        "auprc": float(average_precision_score(labels, probabilities)),
        "acc": float(accuracy_score(labels, predicted)),
        "mcc": float(matthews_corrcoef(labels, predicted)),
        "f1": float(f1_score(labels, predicted)),
        "sen": float(tp / (tp + fn)),
        "spe": float(tn / (tn + fp)),
    }


@torch.no_grad()
def predict(model, task, indices, graph_mode, device):
    model.eval()
    probabilities = []
    for start in range(0, len(indices), 512):
        batch_indices = indices[start:start + 512]
        sequences, graphs = prepare_batch(
            task.sequences[batch_indices], graph_mode, device)
        probabilities.append(
            model.predict_proba(sequences, graphs)[:, 1].cpu().numpy())
    return task.labels[indices].copy(), np.concatenate(probabilities)


def evaluate(model, task, indices, graph_mode, device):
    labels, probabilities = predict(model, task, indices, graph_mode, device)
    return scores(labels, probabilities)


def triplet_loss(embedding, labels):
    positive = torch.empty(len(labels), dtype=torch.long, device=labels.device)
    negative = torch.empty_like(positive)
    for label in (0, 1):
        current = torch.where(labels == label)[0]
        opposite = torch.where(labels != label)[0]
        positive[current] = current.roll(1)
        negative[current] = opposite[
            torch.arange(len(current), device=labels.device) % len(opposite)]
    return F.triplet_margin_loss(
        embedding, embedding[positive], embedding[negative], margin=2.0)


def batch_loss(model, task, sampler, graph_mode, device):
    indices = sampler.next()
    sequences, graphs = prepare_batch(task.sequences[indices], graph_mode, device)
    labels = torch.as_tensor(task.labels[indices], dtype=torch.long, device=device)
    embedding = model(sequences, graphs)
    probabilities = model.block2(embedding)
    classification = F.nll_loss(probabilities.clamp_min(1e-8).log(), labels)
    metric = triplet_loss(embedding, labels)
    return classification + Tripletweight * metric, classification, metric


def gradient_alignment(target_gradients, auxiliary_gradients):
    dot = sum((first * second).sum()
              for first, second in zip(target_gradients, auxiliary_gradients))
    target_norm = sum(gradient.square().sum() for gradient in target_gradients)
    auxiliary_norm = sum(gradient.square().sum()
                         for gradient in auxiliary_gradients)
    cosine = dot / (target_norm.sqrt() * auxiliary_norm.sqrt() + 1e-12)
    return dot, target_norm, auxiliary_norm, cosine


def print_epoch(stage, epoch, epochs, loss, score, extra="", data_name=None):
    loss_text = f"Loss {loss:.4f}  " if loss is not None else ""
    metric_text = ""
    if score is not None:
        metric_text = (
            f"AUC {score['auc']:.4f}  AUPRC {score['auprc']:.4f}  "
            f"ACC {score['acc']:.4f}  MCC {score['mcc']:.4f}  "
            f"F1 {score['f1']:.4f}  Sen {score['sen']:.4f}  "
            f"Spe {score['spe']:.4f}  ")
    data_text = f"  [{data_name}]" if data_name else ""
    print(f"{stage:<18} epoch {epoch:>2}/{epochs}  {loss_text}"
          f"{metric_text}{extra}{data_text}".rstrip())


def multi_domain_stage(model, tasks, target, auxiliary, graph_mode, epochs,
                       steps, batch, lr, device, on_epoch=None, on_step=None,
                       stage="uniform multi-task", seed_offset=0,
                       patience=Dynamicpatience, min_delta=MinDelta):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    parameters = [parameter for name, parameter in model.named_parameters()
                  if parameter.requires_grad and "layernorm" not in name]
    shared_rng = np.random.default_rng(Seed + seed_offset)
    target_rng = shared_rng
    auxiliary_rng = {name: shared_rng for name in auxiliary}
    history = []
    best_monitor = float("-inf")
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        target_sampler = BalancedSampler(tasks[target], batch, target_rng)
        auxiliary_samplers = {
            name: BalancedSampler(tasks[name], batch, auxiliary_rng[name])
            for name in auxiliary
        }
        losses, cosines = [], []
        conflicts = 0
        offset = (epoch - 1) * steps
        schedule = task_schedule(auxiliary, steps, offset)

        for step, name in enumerate(schedule):
            optimizer.zero_grad(set_to_none=True)
            target_loss, _, _ = batch_loss(
                model, tasks[target], target_sampler, graph_mode, device)
            target_gradients = torch.autograd.grad(target_loss, parameters)

            auxiliary_loss, _, _ = batch_loss(
                model, tasks[name], auxiliary_samplers[name], graph_mode, device)
            auxiliary_gradients = torch.autograd.grad(auxiliary_loss, parameters)

            dot, target_norm, auxiliary_norm, cosine = gradient_alignment(
                target_gradients, auxiliary_gradients)
            cosine_value = cosine.detach().item()
            cosines.append(cosine_value)
            conflict = dot.detach().item() < 0
            conflicts += int(conflict)
            project = Useprojection and conflict

            if on_step is not None:
                weight = Auxiliaryweight
                ordinary_dot = target_norm + weight * dot
                ordinary_norm = (
                    target_norm + 2 * weight * dot +
                    weight * weight * auxiliary_norm
                ).clamp_min(0)
                if conflict:
                    projected_dot = dot - dot * target_norm / (target_norm + 1e-12)
                    projected_norm = (
                        auxiliary_norm - dot.square() / (target_norm + 1e-12)
                    ).clamp_min(0)
                else:
                    projected_dot = dot
                    projected_norm = auxiliary_norm
                combined_projected_dot = target_norm + weight * projected_dot
                combined_projected_norm = (
                    target_norm + 2 * weight * projected_dot +
                    weight * weight * projected_norm
                ).clamp_min(0)
                on_step({
                    "epoch": epoch,
                    "step": step + 1,
                    "global_step": offset + step + 1,
                    "auxiliary_task": name,
                    "raw_cosine": cosine_value,
                    "conflict": bool(conflict),
                    "projection_applied": bool(project),
                    "target_norm": target_norm.sqrt().detach().item(),
                    "auxiliary_norm": auxiliary_norm.sqrt().detach().item(),
                    "ordinary_alignment": (
                        ordinary_dot /
                        (target_norm.sqrt() * ordinary_norm.sqrt() + 1e-12)
                    ).detach().item(),
                    "projected_alignment": (
                        combined_projected_dot /
                        (target_norm.sqrt() * combined_projected_norm.sqrt() + 1e-12)
                    ).detach().item(),
                })

            for parameter, target_gradient, auxiliary_gradient in zip(
                    parameters, target_gradients, auxiliary_gradients):
                if project:
                    auxiliary_gradient = auxiliary_gradient - (
                        dot / (target_norm + 1e-12)) * target_gradient
                parameter.grad = (target_gradient +
                                  Auxiliaryweight * auxiliary_gradient).detach()
            optimizer.step()
            losses.append(float(target_loss.detach()))

        epoch_loss = float(np.mean(losses))
        monitor = -epoch_loss
        if monitor > best_monitor + min_delta:
            best_monitor = monitor
            stale_epochs = 0
        else:
            stale_epochs += 1
        keep_checkpoint = (epoch == epochs or
                           (patience is not None and stale_epochs >= patience))
        record = {
            "epoch": epoch,
            "loss": epoch_loss,
            "gradient_cosine": float(np.mean(cosines)),
            "conflict_rate": conflicts / steps,
            "selected_by_patience": keep_checkpoint,
        }
        history.append(record)
        extra = (f"  GradCos {record['gradient_cosine']:.3f}  "
                 f"Conflict {record['conflict_rate']:.2f}")
        if keep_checkpoint:
            extra += "  SELECTED CHECKPOINT"
        print_epoch(stage, epoch, epochs, epoch_loss, None, extra)
        if on_epoch is not None:
            on_epoch(record, model)
        if patience is not None and stale_epochs >= patience:
            print(f"Early stopping {stage} after epoch {epoch}.")
            break
    return history


def calibrate_auxiliary(model, tasks, target, auxiliary, graph_mode,
                        steps, batch, device, seed_offset=0, quiet=False):
    parameters = [parameter for name, parameter in model.named_parameters()
                  if parameter.requires_grad and "layernorm" not in name]
    was_training = model.training
    model.eval()
    rows = []

    for index, name in enumerate(auxiliary):
        if not quiet:
            print(
                f"Calibrating auxiliary task {index + 1}/{len(auxiliary)}: "
                f"{name} ({steps} batches)", flush=True)
        target_sampler = BalancedSampler(
            tasks[target], batch,
            np.random.default_rng(Affinityseed + 10000 + seed_offset))
        auxiliary_sampler = BalancedSampler(
            tasks[name], batch,
            np.random.default_rng(Affinityseed + 20000 + seed_offset + index))
        cosines = []
        conflicts = 0

        for _ in range(steps):
            target_total_loss, _, _ = batch_loss(
                model, tasks[target], target_sampler, graph_mode, device)
            target_gradients = torch.autograd.grad(
                target_total_loss, parameters)
            auxiliary_total_loss, _, _ = batch_loss(
                model, tasks[name], auxiliary_sampler, graph_mode, device)
            auxiliary_gradients = torch.autograd.grad(
                auxiliary_total_loss, parameters)
            dot, _, _, cosine = gradient_alignment(
                target_gradients, auxiliary_gradients)
            conflicts += int(dot.detach().item() < 0)
            cosines.append(cosine.detach().item())

        row = {
            "task": name,
            "steps": steps,
            "conflicts": conflicts,
            "conflict_rate": conflicts / steps,
            "mean_cosine": float(np.mean(cosines)),
        }
        rows.append(row)
        if not quiet:
            print(
                f"calibration {name:<18}  Conflict "
                f"{row['conflict_rate']:.4f} ({conflicts}/{steps})  "
                f"MeanCos {row['mean_cosine']:.4f}  [training split]",
                flush=True)

    model.train(was_training)
    model.zero_grad(set_to_none=True)
    rows.sort(key=lambda row: (
        row["conflict_rate"], -row["mean_cosine"], row["task"]))
    return rows[0]["task"], rows


def initialize_affinity(model, tasks, target, auxiliary, graph_mode,
                        steps, batch, device, rounds):
    statistics = {
        name: {"audits": 0, "steps": 0, "conflicts": 0,
               "cosine_sum": 0.0}
        for name in auxiliary
    }
    probes = []
    for round_index in range(rounds):
        print(
            f"\nInitial gradient calibration {round_index + 1}/{rounds}",
            flush=True)
        selected, rows = calibrate_auxiliary(
            model, tasks, target, auxiliary, graph_mode, steps, batch, device,
            seed_offset=round_index * 1000, quiet=False)
        update_affinity(statistics, rows)
        probes.append({"round": round_index + 1,
                       "selected_task": selected})
    return statistics, probes


def update_affinity(statistics, rows):
    for row in rows:
        current = statistics[row["task"]]
        current["audits"] += 1
        current["steps"] += row["steps"]
        current["conflicts"] += row["conflicts"]
        current["cosine_sum"] += row["mean_cosine"] * row["steps"]


def wilson_interval(conflicts, steps):
    rate = conflicts / steps
    z = 1.96
    center = (rate + z ** 2 / (2 * steps)) / (1 + z ** 2 / steps)
    radius = z * math.sqrt(
        rate * (1 - rate) / steps + z ** 2 / (4 * steps ** 2)
    ) / (1 + z ** 2 / steps)
    return max(0.0, center - radius), min(1.0, center + radius)


def affinity_ranking(statistics):
    rows = []
    for task, values in statistics.items():
        rate = values["conflicts"] / values["steps"]
        low, high = wilson_interval(values["conflicts"], values["steps"])
        rows.append({
            "task": task,
            "audits": values["audits"],
            "steps": values["steps"],
            "conflicts": values["conflicts"],
            "conflict_rate": rate,
            "conflict_ci_low": low,
            "conflict_ci_high": high,
            "mean_cosine": values["cosine_sum"] / values["steps"],
        })
    rows.sort(key=lambda row: (
        row["conflict_rate"], -row["mean_cosine"], row["task"]))
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    return rows


def auxiliary_conflict_rate(task, statistics, history, calibration_cap_steps,
                            current_conflicts=0, current_steps=0):
    prior = statistics[task]
    prior_steps = min(prior["steps"], calibration_cap_steps)
    prior_rate = (prior["conflicts"] / prior["steps"]
                  if prior["steps"] else 0.0)
    conflicts = prior_rate * prior_steps
    steps = prior_steps
    for row in history[task]:
        conflicts += row["conflicts"]
        steps += row["steps"]
    conflicts += current_conflicts
    steps += current_steps
    if not steps:
        raise ValueError(f"No conflict observations for auxiliary task: {task}")
    return conflicts / steps


def auxiliary_participation_probability(conflict_rate):
    conflict_rate = min(max(conflict_rate, 0.0), 1.0)
    return MaxAuxiliaryParticipation * (1.0 - conflict_rate)


def auxiliary_gradient_weight(target_norm, auxiliary_norm):
    norm_limited = MaxAuxiliaryRatio * target_norm / (auxiliary_norm + 1e-12)
    return min(Auxiliaryweight, norm_limited)


def print_affinity(epoch, ranking):
    selected = ranking[0]
    print(
        f"Affinity audit after epoch {epoch}: {selected['task']} selected  "
        f"Conflict {selected['conflict_rate']:.4f} "
        f"({selected['conflicts']}/{selected['steps']})  "
        f"MeanCos {selected['mean_cosine']:.4f}  [training split]")


def select_with_hysteresis(current, ranking):
    challenger = ranking[0]
    if current is None or challenger["task"] == current:
        return challenger["task"], challenger, False
    incumbent = next(row for row in ranking if row["task"] == current)
    switch = (challenger["conflict_ci_high"] <
              incumbent["conflict_ci_low"])
    return (challenger["task"] if switch else current), challenger, switch


def negative_transfer_signal(history, selected):
    if len(history) < Auditwindow:
        return None
    window = history[-Auditwindow:]
    if any(row["selected_auxiliary_task"] != selected for row in window):
        return None
    conflicts = sum(row["conflicts"] for row in window)
    steps = sum(row["gradient_steps"] for row in window)
    low, high = wilson_interval(conflicts, steps)
    mean_cosine = sum(
        row["gradient_cosine"] * row["gradient_steps"] for row in window
    ) / steps
    return {
        "window_epochs": Auditwindow,
        "steps": steps,
        "conflicts": conflicts,
        "conflict_rate": conflicts / steps,
        "conflict_ci_low": low,
        "conflict_ci_high": high,
        "mean_cosine": mean_cosine,
        "triggered": low > 0.5 and mean_cosine < 0.0,
    }


def dynamic_multi_task_stage(model, tasks, target, auxiliary, graph_mode,
                             epochs, steps, batch, lr, device, statistics,
                             optimizer=None,
                             max_auxiliary_ratio=None,
                             patience=Dynamicpatience,
                             min_delta=MinDelta):
    if optimizer is None:
        optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=5e-4)
    parameters = [parameter for name, parameter in model.named_parameters()
                  if parameter.requires_grad and "layernorm" not in name]
    shared_rng = np.random.default_rng(Seed)
    target_rng = shared_rng
    auxiliary_rng = {name: shared_rng for name in auxiliary}
    ranking = affinity_ranking(statistics)
    selected = ranking[0]["task"]
    audits = [{"after_epoch": 0, "selected_task": selected,
               "challenger_task": selected, "switched": True,
               "reason": "initial training-gradient calibration",
               "ranking": ranking}]
    print_affinity(0, ranking)
    history = []
    conflict_history = {
        name: deque(maxlen=Auditwindow) for name in auxiliary
    }
    participation_rng = np.random.default_rng(Seed + 7919)
    max_auxiliary_steps = int(MaxAuxiliaryParticipation * steps)
    last_audit_epoch = 0
    best_monitor = float("inf")
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        target_sampler = BalancedSampler(tasks[target], batch, target_rng)
        auxiliary_sampler = BalancedSampler(
            tasks[selected], batch, auxiliary_rng[selected])
        losses, cosines, weight_conflict_rates = [], [], []
        target_norms, auxiliary_weights = [], []
        auxiliary_gradient_ratios, participation_probabilities = [], []
        auxiliary_steps = 0
        conflicts = 0

        for step_index in range(steps):
            optimizer.zero_grad(set_to_none=True)
            target_loss, _, _ = batch_loss(
                model, tasks[target], target_sampler, graph_mode, device)
            target_gradients = torch.autograd.grad(target_loss, parameters)
            auxiliary_loss, _, _ = batch_loss(
                model, tasks[selected], auxiliary_sampler, graph_mode, device)
            auxiliary_gradients = torch.autograd.grad(
                auxiliary_loss, parameters)
            dot, target_norm, auxiliary_norm, cosine = gradient_alignment(
                target_gradients, auxiliary_gradients)
            conflict = dot.detach().item() < 0
            conflicts += int(conflict)
            cosines.append(cosine.detach().item())
            target_norms.append(target_norm.sqrt().detach().item())

            conflict_rate = auxiliary_conflict_rate(
                selected, statistics, conflict_history, steps,
                current_conflicts=conflicts, current_steps=step_index + 1)
            weight_conflict_rates.append(conflict_rate)
            participation_probability = auxiliary_participation_probability(
                conflict_rate)
            participation_probabilities.append(participation_probability)
            use_auxiliary = (
                auxiliary_steps < max_auxiliary_steps and
                participation_rng.random() < participation_probability)
            auxiliary_weight = 0.0
            if use_auxiliary:
                auxiliary_steps += 1
                auxiliary_weight = auxiliary_gradient_weight(
                    target_norm.sqrt().detach().item(),
                    auxiliary_norm.sqrt().detach().item())
            if max_auxiliary_ratio is not None:
                auxiliary_weight = min(
                    auxiliary_weight,
                    max_auxiliary_ratio * (
                        target_norm.sqrt() /
                        (auxiliary_norm.sqrt() + 1e-12)).detach().item())
            auxiliary_weights.append(auxiliary_weight)
            auxiliary_gradient_ratios.append(
                auxiliary_weight * auxiliary_norm.sqrt().detach().item() /
                (target_norm.sqrt().detach().item() + 1e-12))
            for parameter, target_gradient, auxiliary_gradient in zip(
                    parameters, target_gradients, auxiliary_gradients):
                if Useprojection and conflict and use_auxiliary:
                    auxiliary_gradient = auxiliary_gradient - (
                        dot / (target_norm + 1e-12)) * target_gradient
                parameter.grad = (
                    target_gradient + auxiliary_weight * auxiliary_gradient
                ).detach()
            optimizer.step()
            losses.append(target_loss.detach().item())

        epoch_loss = float(np.mean(losses))
        weight_conflict_rate = float(np.mean(weight_conflict_rates))
        improved = epoch_loss < best_monitor - min_delta
        if improved:
            best_monitor = epoch_loss
            stale_epochs = 0
        else:
            stale_epochs += 1
        keep_checkpoint = (epoch == epochs or
                           (patience is not None and stale_epochs >= patience))
        record = {
            "epoch": epoch,
            "loss": epoch_loss,
            "selected_auxiliary_task": selected,
            "gradient_cosine": float(np.mean(cosines)),
            "target_gradient_norm": float(np.mean(target_norms)),
            "auxiliary_weight": float(np.mean(auxiliary_weights)),
            "auxiliary_gradient_ratio": float(
                np.mean(auxiliary_gradient_ratios)),
            "weight_conflict_rate": weight_conflict_rate,
            "auxiliary_update_steps": auxiliary_steps,
            "auxiliary_participation": auxiliary_steps / steps,
            "auxiliary_participation_probability": float(
                np.mean(participation_probabilities)),
            "conflicts": conflicts,
            "gradient_steps": steps,
            "conflict_rate": conflicts / steps,
            "selected_by_patience": keep_checkpoint,
        }
        history.append(record)
        conflict_history[selected].append({
            "conflicts": conflicts,
            "steps": steps,
        })
        extra = (f"  Task {selected}  GradCos "
                 f"{record['gradient_cosine']:.3f}  Conflict "
                 f"{record['conflict_rate']:.2f}  AuxUse "
                 f"{record['auxiliary_update_steps']}/{steps}  "
                 f"Aux/Target {record['auxiliary_gradient_ratio']:.2f}")
        if keep_checkpoint:
            extra += "  SELECTED CHECKPOINT"
        print_epoch("dynamic multi-task", epoch, epochs, epoch_loss,
                    None, extra)

        if patience is not None and stale_epochs >= patience:
            print(f"Early stopping dynamic multi-task after epoch {epoch}.")
            break

        signal = negative_transfer_signal(history, selected)
        may_audit = (epoch < Selectionepochs and signal is not None and
                     epoch - last_audit_epoch >= Auditwindow)
        if not may_audit or not signal["triggered"]:
            continue

        previous = selected
        _, rows = calibrate_auxiliary(
            model, tasks, target, auxiliary, graph_mode,
            steps, batch, device, seed_offset=epoch * 100, quiet=True)
        update_affinity(statistics, rows)
        ranking = affinity_ranking(statistics)
        selected, challenger, switched = select_with_hysteresis(
            selected, ranking)
        last_audit_epoch = epoch
        audits.append({"after_epoch": epoch,
                       "selected_task": selected,
                       "challenger_task": challenger["task"],
                       "switched": switched,
                       "reason": "persistent negative-transfer signal",
                       "trigger": signal,
                       "ranking": ranking})
        print(
            f"Negative-transfer audit after epoch {epoch}: "
            f"Conflict {signal['conflict_rate']:.4f} "
            f"(95% CI {signal['conflict_ci_low']:.4f}-"
            f"{signal['conflict_ci_high']:.4f}), "
            f"MeanCos {signal['mean_cosine']:.4f} ")
        print_affinity(epoch, [
            next(row for row in ranking if row["task"] == selected),
            *[row for row in ranking if row["task"] != selected],
        ])
        action = f"switched from {previous}" if switched else "retained"
        print(f"Auxiliary task {selected} {action}.")
    return history, audits


def refinement_stage(model, task, graph_mode, epochs, steps, batch, lr, device,
                     stage="target refinement", seed_offset=0,
                     optimizer=None, patience=Refinementpatience,
                     min_delta=MinDelta):
    if optimizer is None:
        optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=5e-4)
    rng = np.random.default_rng(Seed + seed_offset)
    history = []
    best_monitor = float("inf")
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        sampler = BalancedSampler(task, batch, rng)
        losses = []
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = batch_loss(model, task, sampler, graph_mode, device)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))

        epoch_loss = float(np.mean(losses))
        improved = epoch_loss < best_monitor - min_delta
        if improved:
            best_monitor = epoch_loss
            stale_epochs = 0
        else:
            stale_epochs += 1
        keep_checkpoint = (epoch == epochs or
                           (patience is not None and stale_epochs >= patience))
        record = {
            "epoch": epoch,
            "loss": epoch_loss,
            "selected_by_patience": keep_checkpoint,
        }
        history.append(record)
        extra = ""
        if keep_checkpoint:
            extra += "  SELECTED CHECKPOINT"
        print_epoch(stage, epoch, epochs, epoch_loss, None, extra)
        if patience is not None and stale_epochs >= patience:
            print(f"Early stopping {stage} after epoch {epoch}.")
            break
    return history


def checkpoint_content(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, torch.nn.Module):
        return checkpoint.state_dict(), {}
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unsupported checkpoint: {path}")
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint has no model weights: {path}")
    return state, checkpoint


def load_checkpoint(model, path):
    state, metadata = checkpoint_content(path)
    state = {(key[7:] if key.startswith("module.") else key): value
             for key, value in state.items()}
    for layer in ("gat1", "gat2", "gat3"):
        key = f"{layer}.lin.weight"
        if key in state:
            weight = state.pop(key)
            state[f"{layer}.lin_src.weight"] = weight
            state[f"{layer}.lin_dst.weight"] = weight
    model.load_state_dict(state, strict=True)
    return metadata


def evaluate_checkpoint(path, target, device):
    model = initialize_model(device, Seed)
    metadata = load_checkpoint(model, path)
    graph_mode = metadata.get("graph_mode", Checkpointgraphmode)
    task = load_split_task(Datasetfiles[target], target)
    score = evaluate(model, task, task.test, graph_mode, device)
    print(f"Checkpoint: {path}")
    print(f"Target: {target}  Graph mode: {graph_mode}  Test rows: {len(task.test)}")
    print_epoch("evaluation", 1, 1, None, score, data_name="target test")
    return score


def train(save=True):
    global Seed, Affinityseed
    started = time.time()
    base_seed = Seed
    Affinityseed = base_seed
    seed_all(base_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if Target not in Datasetfiles:
        raise ValueError(f"Unknown target: {Target}")

    if Checkpoint:
        path = Path(Checkpoint)
        if not path.is_absolute():
            path = Root / path
        return evaluate_checkpoint(path, Target, device)

    modification = Target.split("_", 1)[0]
    target_files = {
        name: filename for name, filename in Datasetfiles.items()
        if name.startswith(f"{modification}_")
    }
    tasks = {name: load_split_task(filename, name)
             for name, filename in target_files.items()}
    auxiliary = sorted(name for name in tasks if name != Target)
    calibration_rounds = 1 if Smoke else Initialcalibrations

    print(f"Device: {device}")
    print("Method: iDNA_GAT gradient-affinity-guided cross-task learning")
    print(f"Target task: {Target}")
    print(f"Model seed: {Seed}")
    print(f"Affinity sampling seed: {Affinityseed}")
    print(f"Split seed: {Splitseed}")
    print(f"Auxiliary tasks ({len(auxiliary)}): {', '.join(auxiliary)}")
    print(f"Graph mode: {Graphmode}")
    print(f"Affinity calibration loss: classification + "
          f"{Tripletweight:g} * Triplet loss")
    print(
        f"Task selection: {calibration_rounds} initial calibration rounds; "
        f"event-triggered audit before epoch {Selectionepochs}")
    print(f"Target train/test: {len(tasks[Target].train)}/"
          f"{len(tasks[Target].test)}")
    dynamic_epochs = 1 if Smoke else Dynamicepochs
    refinement_epochs = 1 if Smoke else Refinementepochs
    steps = 1 if Smoke else batches_per_epoch(tasks[Target], Batch)
    seed_all(base_seed)
    model = IDNAGAT().to(device)
    probe_model = initialize_model(device, base_seed)
    print(f"Target batches/epoch: {steps}")
    print(f"Maximum epochs: {dynamic_epochs} + {refinement_epochs}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}\n")

    affinity, initial_probes = initialize_affinity(
        probe_model, tasks, Target, auxiliary, Graphmode, steps, Batch, device,
        calibration_rounds)
    del probe_model

    dynamic_history, affinity_audits = dynamic_multi_task_stage(
        model, tasks, Target, auxiliary, Graphmode, dynamic_epochs,
        steps, Batch, Multidomainlr, device, affinity,
        patience=Dynamicpatience)

    refinement_history = refinement_stage(
        model, tasks[Target], Graphmode, refinement_epochs,
        steps, Batch, Refinementlr, device, seed_offset=1,
        patience=Refinementpatience)

    target_task = tasks[Target]
    test_labels, test_probabilities = predict(
        model, target_task, target_task.test, Graphmode, device)
    final_test = scores(test_labels, test_probabilities)
    test_sequences = ["".join("ACGT"[int(base)] for base in row)
                      for row in target_task.sequences[target_task.test]]
    run_folder = Root / "runs" / f"{Target.replace(' ', '_').replace('.', '')}_seed{Seed}"
    if not Smoke and save:
        write_evaluation_outputs(
            run_folder, Target, test_sequences, test_labels,
            test_probabilities)
    print(
        f"\nFinal checkpoint: target refinement epoch "
        f"{refinement_history[-1]['epoch']} "
        f"(test AUC {final_test['auc']:.4f}).")

    result = {
        "method": "iDNA_GAT gradient-affinity-guided cross-task learning",
        "target": Target,
        "auxiliary_tasks": auxiliary,
        "selected_auxiliary_tasks": list(dict.fromkeys(
            audit["selected_task"] for audit in affinity_audits)),
        "split": "provided 90% train / 10% test CSV files",
        "split_seed": Splitseed,
        "data_file": Datasetfiles[Target],
        "split_files": {
            "train": f"Split/train/{Path(Datasetfiles[Target]).with_suffix('.csv').name}",
            "test": f"Split/test/{Path(Datasetfiles[Target]).with_suffix('.csv').name}",
        },
        "split_counts": {
            "train": {
                "rows": int(len(target_task.train)),
                "positive": int(np.sum(target_task.labels[target_task.train] == 1)),
                "negative": int(np.sum(target_task.labels[target_task.train] == 0)),
            },
            "test": {
                "rows": int(len(target_task.test)),
                "positive": int(np.sum(target_task.labels[target_task.test] == 1)),
                "negative": int(np.sum(target_task.labels[target_task.test] == 0)),
            },
        },
        "seed": Seed,
        "affinity_sampling_seed": Affinityseed,
        "affinity_seed": Affinityseed,
        "reproducibility": (
            "the model seed is recorded; CUDA scatter reductions may not be "
            "bitwise deterministic"),
        "epochs": {"dynamic_multi_task": dynamic_epochs,
                   "target_refinement": refinement_epochs},
        "epochs_completed": {
            "dynamic_multi_task": len(dynamic_history),
            "target_refinement": len(refinement_history),
        },
        "early_stopping": {
            "monitor": "mean target-training loss plateau",
            "patience": {
                "dynamic_multi_task": Dynamicpatience,
                "target_refinement": Refinementpatience,
            },
            "min_delta": MinDelta,
            "checkpoint": "last epoch at patience stop or epoch limit",
        },
        "learning_rates": {"dynamic_multi_task": Multidomainlr,
                           "target_refinement": Refinementlr},
        "graph_augmentation_probability": model.aug_prob,
        "batch_size": Batch,
        "triplet_weight": Tripletweight,
        "target_batches_per_epoch": steps,
        "dynamic_task_selection": {
            "data": "training splits only",
            "model_mode": "eval mode; dropout and graph augmentation disabled",
            "steps_per_task": steps,
            "initial_calibration_rounds": calibration_rounds,
            "audit_policy": "event-triggered; no fixed recalibration interval",
            "negative_transfer_window_epochs": Auditwindow,
            "selection_lock_epoch": Selectionepochs,
            "audit_trigger": (
                "the current task's rolling conflict-rate 95% Wilson lower "
                "bound exceeds 0.5 and rolling mean gradient cosine is negative"),
            "switch_rule": (
                "switch only when the challenger's cumulative conflict-rate "
                "95% Wilson upper bound is below the incumbent's lower bound"),
            "target_batches": "same deterministic target batches for every task",
            "criterion": (
                "lowest cumulative conflict rate, then highest mean gradient "
                "cosine, then task name"),
            "initial_probes": initial_probes,
            "audits": affinity_audits,
        },
        "projection_policy": (
            "project every conflicting auxiliary gradient onto the target-gradient "
            "normal plane" if Useprojection else
            "keep the full gradient of the dynamically selected low-conflict task"),
        "gradient_projection": Useprojection,
        "auxiliary_weight": Auxiliaryweight,
        "auxiliary_weight_policy": {
            "maximum_update_fraction": MaxAuxiliaryParticipation,
            "participation_seed": Seed + 7919,
            "participation_probability": (
                "maximum_update_fraction * (1 - estimated_conflict_rate)"),
            "conflict_rate_estimation": (
                "initial and event-triggered calibration capped at one epoch, "
                f"plus observations from the latest up to {Auditwindow} training "
                "epochs and the current epoch"),
            "maximum_weighted_auxiliary_to_target_gradient_norm": MaxAuxiliaryRatio,
        },
        "history": {"dynamic_multi_task": dynamic_history,
                    "target_refinement": refinement_history},
        "selection": {
            "dynamic_multi_task": {
                "rule": "stop on training-loss patience or epoch limit",
                "last_epoch": dynamic_history[-1]["epoch"],
            },
            "target_refinement": {
                "rule": "stop on training-loss patience or epoch limit",
                "last_epoch": refinement_history[-1]["epoch"],
            },
            "test_protocol": (
                "the fixed test split is evaluated once after both training "
                "stages; it is not used for stopping or checkpoint selection"),
        },
        "final_test": final_test,
        "checkpoint_rule": (
            "refinement starts from the final dynamic-stage weights; save the "
            "final refinement-stage weights at patience stop or epoch limit"),
        "seconds": time.time() - started,
    }

    if not Smoke and save:
        run_folder.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": model.state_dict(),
            "method": result["method"],
            "target": Target,
            "graph_mode": Graphmode,
            "result": result,
        }, run_folder / "checkpoint.pt")
        (run_folder / "metrics.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    train()
