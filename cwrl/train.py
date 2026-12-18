"""Train fresh models and write per-epoch metrics without contacting a tracking service."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

from .collect import REVISION
from .model import ResponseModel, batch, cross_plate_directions, load_conditions


TARGETS = ("mean", "plate6", "plate14")


def plate_target(plates, target):
    """Training/selection target: the mean of both plates, or one plate only (cross-plate protocol)."""
    return plates.mean(dim=0) if target == "mean" else plates[TARGETS.index(target) - 1]


@torch.inference_mode()
def evaluate(model, conditions, identity, device, *, per_drug=False, target="mean"):
    totals = {}
    for item in conditions:
        features, cells, plates = batch(item, identity, device)
        full, residual = model(features, cells)
        observed = plate_target(plates, target)
        specific = observed - observed.mean(dim=0)
        stats = torch.stack((
            (full - observed).square().mean(), (residual - specific).square().mean(),
            (residual * specific).mean(), residual.square().mean(), specific.square().mean(),
        )).cpu().numpy()
        subtotal, count = totals.get(item.drug, (np.zeros(5), 0))
        totals[item.drug] = (subtotal + stats * len(cells), count + len(cells))
    def scores(moments):
        full_mse, residual_mse, cross, p2, y2 = moments
        scale = np.sqrt(p2 * y2)
        return {"response_mse": float(full_mse), "residual_mse": float(residual_mse),
                "residual_correlation": float(cross / scale) if scale > 0 else None,
                "prediction_residual_rms": float(np.sqrt(p2)),
                "observed_residual_rms": float(np.sqrt(y2))}

    drug_moments = {name: total / count for name, (total, count) in totals.items()}
    aggregate = scores(np.mean(list(drug_moments.values()), axis=0))
    if per_drug:
        return aggregate, [{"drug": drug, "matched_cell_lines": totals[drug][1], **scores(values)}
                           for drug, values in sorted(drug_moments.items())]
    return aggregate


def train_epoch(model, optimizer, conditions, order, identity, device, projection, weight, target="mean"):
    model.train()
    losses = []
    for index in order:
        features, cells, plates = batch(conditions[index], identity, device)
        full, residual = model(features, cells)
        observed = plate_target(plates, target)
        response_loss = (full - observed).square().mean()
        auxiliary = response_loss.new_zeros(())
        if weight:
            specific = observed - observed.mean(dim=0)
            auxiliary = ((residual - specific) @ projection).square().mean()
        loss = response_loss + weight * auxiliary
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(torch.stack((response_loss.detach(), auxiliary.detach(), (weight * auxiliary).detach(), loss.detach())))
    return torch.stack(losses).cpu().tolist()


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_checkpoint(output, name, model, genes, vocab, weight, config, epoch):
    temporary = output / f"{name}.tmp"
    state = {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()}
    torch.save({"state_dict": state, "genes": genes, "cell_lines": vocab,
                "lambda": weight, "rank": config["rank"], "epochs": config["epochs"],
                "checkpoint_epoch": epoch}, temporary)
    temporary.replace(output / f"{name}.pt")


def run(args):
    config = json.loads(args.config.read_text())
    patience = config.get("patience")
    if patience is not None and (not isinstance(patience, int) or patience < 1):
        raise ValueError("patience must be a positive integer")
    selectors = tuple(config.get("selection_metrics", ("residual_mse",)))
    if (not selectors or len(set(selectors)) != len(selectors)
            or not set(selectors) <= {"response_mse", "residual_mse"}
            or (patience is None and "selection_metrics" in config)):
        raise ValueError("Explicit checkpoint selection requires patience and valid distinct metrics")
    target = config.get("train_target", "mean")
    if target not in TARGETS:
        raise ValueError(f"train_target must be one of {TARGETS}")
    projection_kind = config.get("projection", "cross_plate")
    if projection_kind not in ("cross_plate", "random"):
        raise ValueError("projection must be 'cross_plate' or 'random'")
    device = torch.device(args.device)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("PyTorch MPS is unavailable")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("PyTorch CUDA is unavailable")
    conditions, vocab, genes, audit = load_conditions(args.store, args.inputs)
    train, validation, test = (set(config["splits"][part]) for part in ("train", "val", "test"))
    if train & validation or train & test or validation & test:
        raise ValueError("Drug splits must be disjoint")
    if {item.drug for item in conditions} != train | validation | test:
        raise ValueError("Drug splits do not cover the paired dataset")
    train_items = [item for item in conditions if item.drug in train]
    validation_items = [item for item in conditions if item.drug in validation]
    del conditions
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(config, dataset_revision=REVISION, aggregate_sha256=sha256(args.store),
                    audit=audit, device=str(device), python=platform.python_version(),
                    torch=str(torch.__version__), numpy=np.__version__)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    identity = torch.eye(len(vocab), device=device)
    if projection_kind == "random":
        # Control: seeded random orthonormal directions with the same rank and weight.
        gaussian = np.random.default_rng(1000 + config["seed"]).normal(size=(len(genes), config["rank"]))
        directions = np.linalg.qr(gaussian)[0].astype(np.float32)
    else:
        directions = cross_plate_directions(train_items, 8)[:, :config["rank"]].copy()
    projection = torch.from_numpy(directions).to(device)
    for name, weight in config["weights"].items():
        torch.manual_seed(config["seed"])
        rng = np.random.default_rng(config["seed"])
        model = ResponseModel(len(train_items[0].features), len(vocab), len(genes)).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
        best = {key: (float("inf"), 0) for key in selectors}
        with (
            (args.out / f"{name}.jsonl").open("x") as log,
            (args.out / f"{name}-steps.jsonl").open("x") as steps,
            (args.out / f"{name}-val-drugs.jsonl").open("x") as val_drugs,
        ):
            for epoch in range(1, config["epochs"] + 1):
                started = perf_counter()
                order = rng.permutation(len(train_items))
                losses = train_epoch(model, optimizer, train_items, order,
                                     identity, device, projection, weight, target)
                train_seconds = perf_counter() - started
                for offset, (index, values) in enumerate(zip(order, losses), start=1):
                    item = train_items[index]
                    step = {"epoch": epoch, "optimizer_step": (epoch - 1) * len(train_items) + offset,
                            "drug": item.drug, "dose_um": item.dose,
                            "step/response_mse": values[0], "step/auxiliary_mse": values[1],
                            "step/weighted_auxiliary": values[2], "step/objective": values[3]}
                    print(json.dumps(step), file=steps)
                steps.flush()
                model.eval()
                metrics = {"epoch": epoch, "optimizer_step": epoch * len(train_items),
                           "time/train_seconds": train_seconds}
                train_scores = evaluate(model, train_items, identity, device, target=target)
                val_scores, by_drug = evaluate(model, validation_items, identity, device,
                                               per_drug=True, target=target)
                for split, scores in (("train", train_scores), ("val", val_scores)):
                    metrics.update({f"{split}/{k}": v for k, v in scores.items()})
                for row in by_drug:
                    print(json.dumps({"epoch": epoch, **row}), file=val_drugs)
                val_drugs.flush()
                metrics["time/epoch_seconds"] = perf_counter() - started
                if not all(np.isfinite(list(metrics.values()))):
                    raise ValueError(f"Non-finite metric in {name} epoch {epoch}")
                print(json.dumps(metrics), file=log, flush=True)
                validation_mse = metrics["val/residual_mse"]
                print(name, epoch, validation_mse, flush=True)
                if patience is not None:
                    for key, (best_score, _) in best.items():
                        score = metrics[f"val/{key}"]
                        if score < best_score:
                            best[key] = (score, epoch)
                            stem = f"{name}-{key}" if "selection_metrics" in config else name
                            save_checkpoint(args.out, stem, model, genes, vocab, weight, config, epoch)
                    if all(epoch - chosen >= patience for _, chosen in best.values()):
                        break
        if patience is None:
            save_checkpoint(args.out, name, model, genes, vocab, weight, config, epoch)
            best = {key: (metrics[f"val/{key}"], epoch) for key in selectors}
        checkpoint_epochs = {key: chosen for key, (_, chosen) in best.items()}
        (args.out / f"{name}-completion.json").write_text(json.dumps({
            "epochs_run": epoch, "checkpoint_epoch": checkpoint_epochs.get(
                "residual_mse", next(iter(checkpoint_epochs.values()))),
            "checkpoint_epochs": checkpoint_epochs,
        }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "inputs", "store", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
