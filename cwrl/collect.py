"""Stream official Tahoe shards into resumable per-shard expression aggregates."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
from pathlib import Path
import json
import shutil
import sqlite3
import subprocess
from time import sleep
from uuid import uuid4
import zlib

import numpy as np
import pyarrow.parquet as pq

from .metadata import read_samples

REVISION = "349e2a55f5538a3e73b32a06c6bdd8e9e87011e8"
BASE = f"https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/{REVISION}"
SHARDS = tuple(range(446, 705)) + tuple(range(2560, 2781))
GIB = 1024**3
MAX_DOWNLOAD = 256 * 1024**2
MIN_FREE = 6 * GIB
COLUMNS = ["sample", "plate", "cell_line_id", "genes", "expressions"]


def aggregate(file, samples, token_count):
    sums, counts = {}, {}
    for batch in pq.ParquetFile(file).iter_batches(batch_size=512, columns=COLUMNS):
        sample, plate, cell, genes, expression = batch.columns
        lengths = np.diff(genes.offsets.to_numpy())
        if not np.array_equal(lengths, np.diff(expression.offsets.to_numpy())) or (lengths < 2).any():
            raise ValueError(f"Invalid count lengths in {file}")
        start = np.r_[0, np.cumsum(lengths[:-1])]
        tokens = genes.flatten().to_numpy()
        raw = expression.flatten().to_numpy().astype(np.float64)
        raw[start] = 0
        if (raw < 0).any() or tokens.min() < 0 or tokens.max() >= token_count:
            raise ValueError(f"Invalid gene tokens or counts in {file}")
        totals = np.add.reduceat(raw, start)
        values = np.log1p(10000 * raw / np.repeat(np.maximum(totals, 1), lengths))
        rows = {}
        for i, (well, plate_id, line) in enumerate(zip(sample.to_pylist(), plate.to_pylist(), cell.to_pylist())):
            if well not in samples or not line or totals[i] <= 0:
                continue
            annotated = samples[well]
            if plate_id != annotated[0]:
                raise ValueError(f"Plate mismatch for {well}")
            rows.setdefault((*annotated, line), []).append(i)
        for key, indices in rows.items():
            indices = np.asarray(indices)
            mask = np.zeros(len(lengths), dtype=bool)
            mask[indices] = True
            keep = np.repeat(mask, lengths)
            if key not in sums:
                sums[key] = np.zeros(token_count, dtype=np.float64)
                counts[key] = 0
            sums[key] += np.bincount(tokens[keep], weights=values[keep], minlength=token_count)
            counts[key] += len(indices)
    return sums, counts


def open_store(location):
    db = sqlite3.connect(location)
    db.execute("PRAGMA synchronous=FULL")
    db.execute("PRAGMA journal_mode=DELETE")
    db.execute("CREATE TABLE IF NOT EXISTS finished (shard INTEGER PRIMARY KEY)")
    db.execute("""CREATE TABLE IF NOT EXISTS aggregates
                  (condition TEXT PRIMARY KEY, n INTEGER NOT NULL, expression BLOB NOT NULL)""")
    return db


def merge(db, number, sums, counts):
    with db:
        for key, values in sums.items():
            condition = json.dumps(key, separators=(",", ":"))
            previous = db.execute("SELECT n, expression FROM aggregates WHERE condition=?",
                                  (condition,)).fetchone()
            count = counts[key]
            if previous:
                n, payload = previous
                values += np.frombuffer(zlib.decompress(payload), dtype="<f4")
                count += n
            payload = zlib.compress(values.astype("<f4").tobytes(), level=1)
            db.execute("INSERT OR REPLACE INTO aggregates VALUES (?, ?, ?)",
                       (condition, count, payload))
        db.execute("INSERT INTO finished VALUES (?)", (number,))


def download(name, destination):
    for attempt in range(1, 6):
        url = f"{BASE}/data/{name}?download=true&attempt={uuid4().hex}"
        result = subprocess.run(
            ["curl", "-fsSL", "--connect-timeout", "15", "--speed-time", "30",
             "--speed-limit", "32768", "--max-time", "180", "--max-filesize",
             str(MAX_DOWNLOAD), url, "-o", str(destination)],
            check=False,
        )
        if result.returncode == 0:
            return
        if result.returncode in (23, 63):
            raise OSError(f"Cannot write {name} within the configured disk limit")
        print(f"{name}: download attempt {attempt}/5 failed (curl {result.returncode})",
              flush=True)
        if attempt < 5:
            sleep(2**attempt)
    raise RuntimeError(f"Official download failed after five attempts: {name}")


def get_source(number, inputs, staging):
    name = f"train-{number:05d}-of-03388.parquet"
    local = inputs / name
    if local.is_file():
        return local
    temporary = staging / name
    try:
        download(name, temporary)
        return temporary
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def collect(db, shards, inputs, staging, samples, token_count, workers):
    completed = {row[0] for row in db.execute("SELECT shard FROM finished")}
    remaining = iter(dict.fromkeys(number for number in shards if number not in completed))
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {}

        def submit():
            number = next(remaining, None)
            if number is None:
                return
            if shutil.disk_usage(staging).free < MIN_FREE + (workers + 1) * MAX_DOWNLOAD:
                raise OSError("Disk reserve reached; all committed shards are safe")
            pending[pool.submit(get_source, number, inputs, staging)] = number

        for _ in range(workers):
            submit()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                number = pending.pop(future)
                try:
                    source = future.result()
                except RuntimeError as error:
                    print(error, flush=True)
                    failed.append(number)
                else:
                    try:
                        sums, counts = aggregate(source, samples, token_count)
                        merge(db, number, sums, counts)
                    finally:
                        if source.parent == staging:
                            source.unlink(missing_ok=True)
                    print(f"{number:05d}: {sum(counts.values()):,} cells", flush=True)
                submit()
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("input"))
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--shards", type=int, nargs="+", default=SHARDS)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    args.store.parent.mkdir(parents=True, exist_ok=True)
    samples, _ = read_samples(args.inputs / "sample_metadata.parquet")
    tokens = pq.read_table(args.inputs / "gene_metadata.parquet", columns=["token_id"])
    token_count = max(tokens["token_id"].to_pylist()) + 1
    staging = args.store.parent / "staging"
    staging.mkdir(exist_ok=True)
    with (args.store.parent / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for partial in staging.glob("train-*-of-03388.parquet"):
            partial.unlink()
        db = open_store(args.store)
        try:
            remaining = args.shards
            for _ in range(3):
                remaining = collect(db, remaining, args.inputs, staging,
                                    samples, token_count, args.workers)
                if not remaining:
                    break
            if remaining:
                raise RuntimeError(f"Official shards still missing after retries: {remaining}")
        finally:
            db.close()


if __name__ == "__main__":
    main()
