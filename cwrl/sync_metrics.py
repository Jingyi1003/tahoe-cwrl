"""Upload completed local metric histories to an explicitly selected W&B project."""
import argparse
import csv
import json
import os
from pathlib import Path

import wandb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--entity", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--evaluation-dir", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.run_dir / "manifest.json").read_text())
    run_data = {}
    for model, weight in manifest["weights"].items():
        with (args.run_dir / f"{model}.jsonl").open() as lines:
            history = [json.loads(line) for line in lines]
        finish = args.run_dir / f"{model}-completion.json"
        completed = json.loads(finish.read_text()) if finish.exists() else {
            "epochs_run": manifest["epochs"], "checkpoint_epoch": manifest["epochs"]}
        if not 1 <= completed["checkpoint_epoch"] <= completed["epochs_run"] <= manifest["epochs"]:
            raise ValueError(f"{model} has invalid completion metadata")
        if [row["epoch"] for row in history] != list(range(1, completed["epochs_run"] + 1)):
            raise ValueError(f"{model} has an incomplete epoch history")
        with (args.run_dir / f"{model}-steps.jsonl").open() as lines:
            steps = [json.loads(line) for line in lines]
        if len(steps) != history[-1]["optimizer_step"]:
            raise ValueError(f"{model} has an incomplete step history")
        with (args.run_dir / f"{model}-val-drugs.jsonl").open() as lines:
            val_drugs = [json.loads(line) for line in lines]
        run_data[model] = (weight, history, steps, val_drugs, completed)

    test_rows = []
    if args.evaluation_dir:
        with (args.evaluation_dir / "drug_dose_metrics.csv").open(newline="") as handle:
            for row in csv.DictReader(handle):
                test_rows.append({k: row[k] if k in ("drug", "plate", "model", "gene_metrics_file")
                                  else float(row[k]) if row[k] else None
                                  for k in row if k != "file"})

    os.environ["WANDB_DISABLE_CODE"] = "true"
    for model, (weight, history, steps, val_drugs, completed) in run_data.items():
        label = "baseline-lam0" if model == "baseline" else f"cwrl-k{manifest['rank']}-lam{weight:g}"
        fold = f"-fold{manifest['outer_fold']:02d}" if "outer_fold" in manifest else ""
        with wandb.init(entity=args.entity, project=args.project, group=args.group,
                        name=f"full-{label}{fold}-seed{manifest['seed']}" + ("-early-stop" if manifest.get("patience") else ""),
                        save_code=False,
                        dir=str(args.run_dir.resolve()),
                        settings=wandb.Settings(x_disable_stats=True),
                        config={"model": model, "lambda": weight, "rank": manifest["rank"],
                                "seed": manifest["seed"], "max_epochs": manifest["epochs"],
                                "patience": manifest.get("patience"), "outer_fold": manifest.get("outer_fold"), **completed,
                                "learning_rate": manifest["learning_rate"],
                                "dataset_revision": manifest["dataset_revision"],
                                "aggregate_sha256": manifest["aggregate_sha256"]}) as run:
            run.define_metric("epoch")
            run.define_metric("train/*", step_metric="epoch")
            run.define_metric("val/*", step_metric="epoch")
            run.define_metric("optimizer_step")
            run.define_metric("step/*", step_metric="optimizer_step")
            run.define_metric("time/*", step_metric="epoch")
            final_steps = {row["optimizer_step"]: row for row in history}
            for row in steps:
                step = row["optimizer_step"]
                metrics = {key: value for key, value in row.items()
                           if key == "optimizer_step" or key.startswith("step/")}
                metrics.update(final_steps.get(step, {}))
                run.log(metrics, step=step)

            def log_table(key, rows):
                columns = list(rows[0])
                table = wandb.Table(columns=columns,
                                    data=[[row[key] for key in columns] for row in rows])
                run.log({key: table})

            log_table("val/per_drug_history", val_drugs)
            if test_rows:
                log_table("test/per_drug_dose_plate", [row for row in test_rows if row["model"] == model])
            if args.evaluation_dir and model == "cwrl":
                artifact = wandb.Artifact("heldout-gene-error-metrics", type="metrics",
                                          description="Per-gene MSE and MAE by drug, dose, model, and plate")
                artifact.add_dir(str(args.evaluation_dir / "gene_metrics"), name="gene_metrics")
                artifact.add_file(str(args.evaluation_dir / "drug_dose_metrics.csv"))
                run.log_artifact(artifact)


if __name__ == "__main__":
    main()
