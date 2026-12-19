"""Fit separate linear-kernel ridge predictors for the matched cell lines."""
import json
import time

import numpy as np

from .run import Experiment, arguments, center, save


def fit_fold(experiment, fold):
    train, val, test, truth = experiment.setup(fold)
    n_drugs = len(experiment.names)
    n_lines, genes = experiment.n_lines, experiment.genes
    labels = np.zeros((n_drugs, n_lines, genes), "f")
    mask = np.zeros((n_drugs, n_lines), bool)
    for i in train + val + test:
        labels[i, experiment.lines[i]] = truth(i).mean(0)
        mask[i, experiment.lines[i]] = True
    features = experiment.features.astype("d")
    features = (features - features[train].mean(0)) / (features[train].std(0) + 1e-8)
    grid = np.power(10.0, np.arange(-1, 7))
    weights = np.zeros((len(grid), n_drugs, n_lines, len(train)))
    for line in range(n_lines):
        available = np.where(mask[train, line])[0]
        ids = np.array(train)[available]
        line_features = features[ids] - features[ids].mean(0)
        centering = np.eye(len(available)) - 1 / len(available)
        cross = (features - features[ids].mean(0)) @ line_features.T
        eigenvalues, vectors = np.linalg.eigh(line_features @ line_features.T)
        for j, alpha in enumerate(grid):
            weights[j, :, line][:, available] = (
                1 / len(available) + (cross @ vectors / (np.maximum(eigenvalues, 0) + alpha))
                @ vectors.T @ centering
            )

    def predict(js, ids):
        predictions = np.zeros((len(js), len(ids), n_lines, genes), "f")
        for line in range(n_lines):
            coeff = weights[js][:, ids, line].reshape(-1, len(train)).astype("f")
            predictions[:, :, line] = (coeff @ labels[train, line]).reshape(len(js), len(ids), genes)
        return predictions

    scores = []
    for j in range(len(grid)):
        predictions = predict([j], val)[0]
        scores.append(float(np.mean([
            np.mean((center(predictions[h, experiment.lines[i]]) - labels[i, experiment.lines[i]]) ** 2,
                    dtype="d") for h, i in enumerate(val)
        ])))
        del predictions
    best = int(np.argmin(scores))
    print(fold, grid[best], scores, time.ctime(), flush=True)
    predictions = predict([best], test)[0]
    rows = [
        experiment.measure(fold, i, truth(i), center(predictions[h, experiment.lines[i]]), "Ridge")
        for h, i in enumerate(test)
    ]
    save(experiment.out / f"Ridge{fold}.csv", rows)
    (experiment.out / f"Ridge{fold}.json").write_text(
        json.dumps(dict(alpha=grid[best], scores=scores, grid=grid.tolist()))
    )


def main():
    args = arguments(__doc__).parse_args()
    experiment = Experiment(args.cache, args.out)
    for fold in args.folds:
        fit_fold(experiment, fold)


if __name__ == "__main__":
    main()
