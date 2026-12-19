"""Independently check fold coverage, centering, and equivalence to the paper offset baseline."""
import csv

import numpy as np

from .run import Experiment, arguments


def main():
    args = arguments(__doc__).parse_args()
    experiment = Experiment(args.cache, args.out)
    names, splits, lines = experiment.names, experiment.splits, experiment.lines
    labels = experiment.labels
    assert len(set(names)) == 94 and all(sum(d in s["test"] for s in splits.values()) == 1 for d in names)
    rows = []
    for fold in args.folds:
        train, val, test, truth = experiment.setup(fold)
        offset = np.zeros((experiment.n_lines, experiment.genes), "d")
        counts = np.zeros(experiment.n_lines)
        for i in train:
            offset[lines[i]] += labels[i][:, lines[i]].mean(0, dtype="d")
            counts[lines[i]] += 1
        offset /= counts[:, None]
        diffs, centering = [], []
        for i in test:
            adjusted = labels[i][:, lines[i]].mean(0, dtype="d") - offset[lines[i]]
            adjusted -= adjusted.mean(0)
            diffs.append(abs(np.mean(adjusted * adjusted) - experiment.reference[names[i]]))
            centering.append(np.max(np.abs(truth(i).mean(1))))
        assert max(diffs) < 1e-9 and max(centering) < 1e-5
        rows.append([fold, len(train), len(val), len(test), int(counts.min()), int(counts.max()),
                     max(diffs), max(centering)])
        print(rows[-1], flush=True)
    with (args.out / "audit.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("fold train val test min_train_drugs_per_line max_train_drugs_per_line "
                        "max_abs_diff_vs_paper_offset_mse max_abs_centered_mean".split())
        writer.writerows(rows)


if __name__ == "__main__":
    main()
