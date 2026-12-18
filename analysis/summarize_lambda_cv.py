"""Select fold-specific weights from seed-42 validation histories only."""
import argparse
import csv
import json
from pathlib import Path

METRICS = ("response_mse", "residual_mse")
WEIGHTS = (0., 1e-7, 3e-7, 1e-6, 3e-6)
SEEDS = (42, 43, 44)
FOLDS = range(1, 6)


def label(weight):
    return f"{weight:g}".replace("e-0","e-")


def scores(base, sweep, fold, seed, weight):
    if weight in (0., 1e-6):
        directory = base / f"fold-{fold}-seed-{seed}"
    else:
        directory = sweep / "runs" / f"fold-{fold}-lam-{label(weight)}-seed-{seed}"
    method = "cwrl" if weight else "baseline"
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["outer_fold"] == fold and manifest["seed"] == seed
    assert manifest["weights"][method] == weight and manifest["rank"] == 2
    original = json.loads((base / f"fold-{fold}-seed-42" / "manifest.json").read_text())
    for field in ("splits", "aggregate_sha256", "learning_rate", "epochs", "patience", "selection_metrics"):
        assert manifest[field] == original[field], field
    history = [json.loads(line) for line in (directory / f"{method}.jsonl").read_text().splitlines()]
    saved = json.loads((directory / f"{method}-completion.json").read_text())
    assert len(history) == saved["epochs_run"]
    result = {}
    for metric in METRICS:
        winner = min(history, key=lambda row: row[f"val/{metric}"])
        assert winner["epoch"] == saved["checkpoint_epochs"][metric]
        result[metric] = {"epoch": winner["epoch"], "mse": winner[f"val/{metric}"]}
    return result


def screen(base, sweep, output):
    results, choices = {}, {}
    for fold in FOLDS:
        results[fold] = {weight: scores(base, sweep, fold, 42, weight)
                         for weight in WEIGHTS}
        choices[fold] = {}
        for metric in METRICS:
            chosen = min(WEIGHTS, key=lambda weight: results[fold][weight][metric]["mse"])
            zero = results[fold][0.][metric]["mse"]
            best = results[fold][chosen][metric]["mse"]
            choices[fold][metric] = dict(weight=chosen, baseline=zero, selected=best,
                                         relative_change=(best/zero-1))
    eligible = {metric: sum(choices[fold][metric]["weight"] != 0 for fold in FOLDS) >= 2
                for metric in METRICS}
    jobs = []
    for fold in FOLDS:
        weights = {choices[fold][metric]["weight"] for metric in METRICS if eligible[metric]}
        for weight in sorted(weights - {0., 1e-6}):
            for seed in SEEDS[1:]:
                name = f"fold-{fold}-lam-{label(weight)}-seed-{seed}"
                template = json.loads((sweep / "configs" / f"fold-{fold}-lam-{label(weight)}-seed-42.json").read_text())
                (sweep / "configs" / f"{name}.json").write_text(json.dumps(dict(template,seed=seed),indent=2)+"\n")
                jobs.append(name)
    (sweep / "replication_jobs.txt").write_text("".join(job+"\n" for job in jobs))
    report = dict(screening_seed=42, rank=2, grid=list(WEIGHTS), validation=results,
                  selection=choices, eligible_for_replication=eligible, new_replication_jobs=jobs)
    (output / "lambda_cv_screen.json").write_text(json.dumps(report, indent=2)+"\n")
    return report


def confirm(base, sweep, output):
    report = json.loads((output / "lambda_cv_screen.json").read_text())
    rows = []
    for fold_id, selection in report["selection"].items():
        fold = int(fold_id)
        for metric, choice in selection.items():
            if not report["eligible_for_replication"][metric]:
                continue
            for seed in SEEDS[1:]:
                weight = choice["weight"]
                fixed = scores(base,sweep,fold,seed,0.)[metric]
                candidate = fixed if weight == 0 else scores(base,sweep,fold,seed,weight)[metric]
                rows.append(dict(fold=fold,seed=seed,metric=metric,weight=weight,
                                 baseline=fixed["mse"],candidate=candidate["mse"],
                                 delta=candidate["mse"]-fixed["mse"],
                                 relative_change=candidate["mse"]/fixed["mse"]-1,
                                 baseline_epoch=fixed["epoch"],candidate_epoch=candidate["epoch"]))
    aggregate = {}
    for metric in METRICS:
        part = [row for row in rows if row["metric"] == metric]
        if not part:
            continue
        active = [row for row in part if row["weight"] != 0]
        aggregate[metric] = dict(fold_seed_pairs=len(part), active_pairs=len(active),
                                 active_pairs_improved=sum(row["delta"]<0 for row in active),
                                 mean_baseline=sum(row["baseline"] for row in part)/len(part),
                                 mean_candidate=sum(row["candidate"] for row in part)/len(part))
    final = dict(report, replication=rows, replication_summary=aggregate,
                 note="Weights were chosen on seed 42 and checked on seeds 43/44 using the same internal validation drugs. No outer test metrics were consulted.")
    (output / "lambda_cv_results.json").write_text(json.dumps(final,indent=2)+"\n")
    if rows:
        with (output / "lambda_cv_replication.csv").open("w",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=rows[0].keys(),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return final


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("screen","confirm"))
    for key in ("base","sweep","output"):
        parser.add_argument(f"--{key}",type=Path,required=True)
    a=parser.parse_args()
    result=(screen if a.stage=="screen" else confirm)(a.base,a.sweep,a.output)
    print(json.dumps(result.get("replication_summary",result["selection"]),indent=2))
