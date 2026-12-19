"""Train the residual heads with the frozen drug-CV folds and paired seeds."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse.linalg import LinearOperator, eigsh

from cwrl.model import ResponseModel

ROOT = Path(__file__).resolve().parents[2]


def center(array):
    return array - array.mean(-2, keepdims=True)


def save(file, rows):
    tmp = file.with_suffix(".tmp")
    with tmp.open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("fold drug lines model seed epoch mean plate6 plate14".split())
        writer.writerows(rows)
    tmp.replace(file)


class Experiment:
    def __init__(self, cache, out):
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        meta = json.loads((cache / "meta.json").read_text())
        self.names, self.lines = meta["drugs"], meta["lines"]
        self.features = np.load(cache / "features.npy")
        self.labels = np.load(cache / "labels.npy", mmap_mode="r")
        self.splits = json.loads((ROOT / "results/drug_cv_splits.json").read_text())
        with (ROOT / "results/analysis/simple_baselines_out_of_fold.csv").open() as stream:
            self.reference = {
                row["drug"]: float(row["residual_mse"])
                for row in csv.DictReader(stream)
                if row["target"] == "plate_mean" and row["model"] == "global_mean+line"
            }
        self.genes = self.labels.shape[-1]
        self.n_lines = self.labels.shape[2]

    def setup(self, fold):
        split = self.splits[str(fold)]
        train, val, test = [
            [i for i, drug in enumerate(self.names) if drug in split[part]]
            for part in ("train", "val", "test")
        ]
        assert len(set(train + val + test)) == len(train + val + test) == len(self.names)
        offset = np.zeros((2, self.n_lines, self.genes), "f")
        counts = np.zeros(self.n_lines, "f")
        for i in train:
            offset += self.labels[i]
            counts[self.lines[i]] += 1
        assert min(counts) > 0
        offset /= counts[None, :, None]

        def truth(i):
            return center((self.labels[i] - offset)[:, self.lines[i], :])

        return train, val, test, truth

    def measure(self, fold, i, targets, pred, model, seed=0, epoch=0):
        mean = targets.mean(0)
        assert pred.shape == mean.shape and np.abs(mean.mean(0)).max() < 1e-5
        mse = [np.mean((pred - target) ** 2, dtype="d") for target in (mean, *targets)]
        drug = self.names[i]
        if model == "Zero":
            assert np.isclose(mse[0], self.reference[drug], rtol=1e-5, atol=1e-10)
        return [fold, drug, len(self.lines[i]), model, seed, epoch, *mse]

    def directions(self, train, truth):
        # Matrix-free symmetric cross-plate operator on training-only adjusted labels.
        residuals = np.empty((2, sum(len(self.lines[i]) for i in train), self.genes), "f")
        n = 0
        for i in train:
            size = len(self.lines[i])
            residuals[:, n:n + size] = truth(i)
            n += size
        a, b = residuals

        def multiply(vector):
            return (a.T @ (b @ vector) + b.T @ (a @ vector)) / (2.0 * n)

        operator = LinearOperator((self.genes, self.genes), matvec=multiply, dtype=np.float32)
        start = np.random.default_rng(42).normal(size=self.genes).astype("f")
        eigenvalues, vectors = eigsh(operator, k=2, which="LA", v0=start, tol=1e-5)
        assert min(eigenvalues) > 0
        print("eigenvalues", eigenvalues, flush=True)
        return torch.from_numpy(vectors.copy())

    def train(self, fold, seeds):
        train, val, test, truth = self.setup(fold)
        print("Fold", fold, len(train), len(val), len(test), time.ctime(), flush=True)
        zero_rows = [
            self.measure(fold, i, truth(i), np.zeros((len(self.lines[i]), self.genes), "f"), "Zero")
            for i in test
        ]
        save(self.out / f"zero{fold}.csv", zero_rows)
        jobs = [(seed, model) for seed in seeds for model in ("MLP", "CWRL")
                if not (self.out / f"{model}{fold}_{seed}.csv").exists()]
        if not jobs:
            return
        projection = self.directions(train, truth)
        identity = np.eye(self.n_lines, dtype="f")
        data = {
            i: (
                torch.from_numpy(np.concatenate((
                    np.broadcast_to(self.features[i], (len(self.lines[i]), len(self.features[i]))),
                    identity[self.lines[i]],
                ), axis=1)),
                torch.from_numpy(truth(i).mean(0)),
            )
            for i in train + val + test
        }
        for seed, model in jobs:
            config = json.loads((ROOT / f"config/drug-cv-v1/fold-{fold}-seed-{seed}.json").read_text())
            assert config["splits"] == self.splits[str(fold)] and config["rank"] == 2
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            # Construct the original two-head model to retain its paired initialization.
            net = ResponseModel(self.features.shape[1], self.n_lines, self.genes).specific
            optimizer = torch.optim.Adam(net.parameters(), lr=config["learning_rate"])
            weight = config["weights"]["baseline" if model == "MLP" else "cwrl"]

            def predict(i):
                pred = net(data[i][0])
                return pred - pred.mean(0)

            best = float("inf")
            history = []
            for epoch in range(1, config["epochs"] + 1):
                for i in rng.permutation(train):
                    error = predict(i) - data[i][1]
                    loss = error.square().mean()
                    if weight:
                        loss = loss + weight * (error @ projection).square().mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                with torch.no_grad():
                    score = np.mean([(predict(i) - data[i][1]).square().mean().item() for i in val])
                history.append(score)
                if score < best:
                    best, step = score, epoch
                    state = {name: value.detach().clone() for name, value in net.state_dict().items()}
                if epoch == 1 or epoch % 10 == 0:
                    print(fold, seed, model, epoch, score, time.ctime(), flush=True)
                if epoch - step >= config["patience"]:
                    break
            net.load_state_dict(state)
            with torch.no_grad():
                rows = [self.measure(fold, i, truth(i), predict(i).numpy(), model, seed, step)
                        for i in test]
            (self.out / f"{model}{fold}_{seed}.json").write_text(json.dumps(history))
            save(self.out / f"{model}{fold}_{seed}.csv", rows)
            print("done", fold, model, seed, step, np.mean([r[6] for r in rows]), time.ctime(), flush=True)


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+", choices=range(1, 6), default=list(range(1, 6)))
    return parser


def main():
    parser = arguments(__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", choices=(42, 43, 44), default=[42, 43, 44])
    args = parser.parse_args()
    torch.set_num_threads(4)
    experiment = Experiment(args.cache, args.out)
    for fold in args.folds:
        experiment.train(fold, args.seeds)


if __name__ == "__main__":
    main()
