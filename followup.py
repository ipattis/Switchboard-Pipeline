"""Follow-up language check for the two frozen exports."""

import json
import random
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from dataset import normalize
from evaluate import bootstrap
from fit import dataset, gold, read
from task import ROUTES

EXTRA = ["id-ID", "it-IT", "ru-RU", "nl-NL", "pl-PL", "he-IL", "th-TH", "vi-VN"]


def build():
    rng = random.Random(128)
    excluded = {
        normalize(r["text"]) for s in ["train", "dev", "test"] for r in dataset(s)
    }
    ids = {r["id"] for s in ["train", "dev"] for r in dataset(s)}
    groups = defaultdict(list)
    with tarfile.open("data/massive.tar.gz", "r|gz") as tar:
        for entry in tar:
            if entry.name not in [f"1.1/data/{loc}.jsonl" for loc in EXTRA]:
                continue
            for r in map(json.loads, tar.extractfile(entry)):
                if r["partition"] == "test" and r["id"] not in ids:
                    groups[r["locale"], r["intent"]].append(r)
    rows = []
    for loc in EXTRA:
        for label, (intent, _) in ROUTES.items():
            pool = groups[loc, intent]
            rng.shuffle(pool)
            count = 0
            for r in pool:
                key = normalize(r["utt"])
                if not key or key in excluded:
                    continue
                excluded.add(key)
                rows.append(
                    dict(locale=loc, id=r["id"], gold=label, text=r["utt"].strip())
                )
                count += 1
                if count == 12:
                    break
            assert count == 12, (loc, count)
    rng.shuffle(rows)
    with open("data/extra.jsonl", "w") as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=f)


def evaluate():
    report = {}
    for split in ["test", "extra", "challenge"]:
        rows = dataset(split)
        stats = {}
        hits = {}
        for name in ["ink", "release", "ridge_export"]:
            d = read(name, split)
            hit = (d["ids"][gold(split)] == d["top"]).astype(int)
            hits[name] = hit
            stats[name] = dict(
                correct=int(hit.sum()),
                accuracy=float(hit.mean()),
                valid=int(np.isin(d["top"], d["ids"]).sum()),
            )
        diff = hits["ridge_export"] - hits["release"]
        stats.update(n=len(rows), delta=diff.mean(), interval=bootstrap(diff, rows))
        report[split] = stats
    Path("runs/followup.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    if "--build" in sys.argv:
        build()
    else:
        evaluate()
