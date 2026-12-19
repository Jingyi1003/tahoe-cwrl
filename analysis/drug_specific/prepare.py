"""Construct the paired residual cache from the official aggregate store."""
import argparse
import json
from pathlib import Path

import numpy as np

from cwrl.model import load_conditions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    data, vocab, genes, audit = load_conditions(args.store, args.inputs)
    print(audit, flush=True)
    assert len(data) == 94 and len(genes) == 62710 and len(vocab) == 49
    assert sum(len(item.lines) for item in data) == 4514
    np.save(out / "features.npy", np.stack([item.features for item in data]))
    labels = np.lib.format.open_memmap(
        out / "labels.npy", mode="w+", dtype="float32",
        shape=(len(data), 2, len(vocab), len(genes)),
    )
    for i, item in enumerate(data):
        labels[i].fill(0)
        labels[i][:, item.lines] = item.residual()
    labels.flush()
    (out / "meta.json").write_text(json.dumps(dict(
        audit=audit, vocab=vocab, drugs=[item.drug for item in data],
        lines=[item.lines.tolist() for item in data], dose=[item.dose for item in data],
    )))


if __name__ == "__main__":
    main()
