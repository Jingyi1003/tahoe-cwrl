"""Upload completed local metric histories to an explicitly selected W&B project."""
import argparse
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
    args = parser.parse_args()
    manifest = json.loads((args.run_dir / "manifest.json").read_text())
    run_data = {}
    for model, weight in manifest["weights"].items():
        with (args.run_dir / f"{model}.jsonl").open() as lines:
            history = [json.loads(line) for line in lines]
        if [row["epoch"] for row in history] != list(range(1, manifest["epochs"] + 1)):
            raise ValueError(f"{model} has an incomplete epoch history")
        with (args.run_dir / f"{model}-steps.jsonl").open() as lines:
            steps = [json.loads(line) for line in lines]
        if len(steps) != history[-1]["optimizer_step"]:
            raise ValueError(f"{model} has an incomplete step history")
        run_data[model] = (weight, history, steps)

    os.environ["WANDB_DISABLE_CODE"] = "true"
    for model, (weight, history, steps) in run_data.items():
        label = "baseline-lam0" if model == "baseline" else f"cwrl-k{manifest['rank']}-lam{weight:g}"
        with wandb.init(entity=args.entity, project=args.project, group=args.group,
                        name=f"full-{label}-seed{manifest['seed']}", save_code=False,
                        dir=str(args.run_dir.resolve()),
                        settings=wandb.Settings(x_disable_stats=True),
                        config={"model": model, "lambda": weight, "rank": manifest["rank"],
                                "seed": manifest["seed"], "epochs": manifest["epochs"],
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


if __name__ == "__main__":
    main()
