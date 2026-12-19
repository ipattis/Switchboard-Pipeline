"""Stratify on intent, with no translations of the same ID across partitions."""

import hashlib
import json
import random
import re
import tarfile
import unicodedata
from collections import defaultdict
from pathlib import Path

from task import LABELS, ROUTES, SEEN, UNSEEN


def normalize(s):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", s).casefold())


def build():
    path = Path("data/massive.tar.gz")
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577"
    )
    intents = {v[0]: k for k, v in ROUTES.items()}
    groups = defaultdict(list)
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            if member.name not in {f"1.1/data/{loc}.jsonl" for loc in SEEN + UNSEEN}:
                continue
            for line in tar.extractfile(member):
                row = json.loads(line)
                if row["intent"] not in intents:
                    continue
                label = intents[row["intent"]]
                item = dict(
                    id=row["id"],
                    locale=row["locale"],
                    text=row["utt"].strip(),
                    gold=label,
                )
                groups[row["partition"], item["locale"], label].append(item)
    rng = random.Random(4729)
    used_text = set()
    used_id = set()
    for split, n, locales in [
        ("test", 12, SEEN + UNSEEN),
        ("dev", 6, SEEN),
        ("train", 24, SEEN),
    ]:
        rows = []
        for label in LABELS:
            same = set()
            for loc in locales:
                pool = groups[split, loc, label]
                rng.shuffle(pool)
                pool.sort(key=lambda r: r["id"] in same)
                count = 0
                for item in pool:
                    key = normalize(item["text"])
                    if not key or key in used_text:
                        continue
                    assert item["id"] not in used_id
                    used_text.add(key)
                    same.add(item["id"])
                    rows.append(item)
                    count += 1
                    if count == n:
                        break
                assert count == n, (split, loc, label, count)
        used_id.update(r["id"] for r in rows)
        rng.shuffle(rows)
        print(split, len(rows), len(set(r["id"] for r in rows)))
        with open(f"data/{split}.jsonl", "w") as f:
            for r in rows:
                if split == "train":
                    del r["gold"]
                print(json.dumps(r, ensure_ascii=False), file=f)


if __name__ == "__main__":
    build()
