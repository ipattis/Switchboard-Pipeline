"""Held-out estimates and paired cluster bootstrap, using the frozen release."""

import json
from pathlib import Path

import numpy as np

from fit import cap, dataset, gold, read, scores
from task import LABELS, SEEN, UNSEEN


def bootstrap(difference, rows):
    # IDs may repeat across translations. Resample whole ID clusters.
    _, group = np.unique([r["id"] for r in rows], return_inverse=True)
    size = np.bincount(group)
    total = np.bincount(group, weights=difference)
    sample = np.random.default_rng(120).integers(len(size), size=(4000, len(size)))
    values = total[sample].sum(1) / size[sample].sum(1)
    return np.percentile(values, [2.5, 97.5]).tolist()


def main():
    selection = json.loads(Path("runs/selection.json").read_text())
    rows = dataset("test")
    y = gold("test")
    sets = {k: read(k, "test") for k in ["ink", "ink_full", "gem", "release"]}
    if Path("runs/ridge_export_test.npz").exists():
        sets["ridge_export"] = read("ridge_export", "test")
    orig = sets["ink"]
    for name in selection["winners"]:
        delta = np.load(f"runs/{name}_effective.npy")
        sets[name] = dict(orig, logits=cap(orig["raw"] + orig["hidden"] @ delta))
    metrics = {}
    hits = {}
    predictions = {}
    for name, ds in sets.items():
        z = ds["logits"]
        pred = z.argmax(1)
        valid = z.max(1) > ds["other"]
        if name in ("ink", "ink_full", "gem", "release", "ridge_export"):
            # Exact ties must follow the model's full-vocabulary argmax order.
            matches = ds["top"][:, None] == ds["ids"][None, :]
            pred = matches.argmax(1)
            valid = matches.any(1)
        full = np.where(valid, pred, -1)
        hits[name] = (full == y).astype(int)
        predictions[name] = [LABELS[i] if i >= 0 else None for i in full]
        stats = scores(z, ds["other"], y)
        stats.update(
            accuracy=float(hits[name].mean()),
            valid=float(valid.mean()),
            tokens=float(ds["length"].mean()),
            correct=int(hits[name].sum()),
        )
        stats["by_language"] = {}
        for loc in SEEN + UNSEEN + ["seen", "unseen"]:
            subset = SEEN if loc == "seen" else UNSEEN if loc == "unseen" else [loc]
            idx = [i for i, r in enumerate(rows) if r["locale"] in subset]
            stats["by_language"][loc] = float(hits[name][idx].mean())
        stats["by_label"] = {
            k: float(hits[name][y == i].mean()) for i, k in enumerate(LABELS)
        }
        metrics[name] = stats
        print(
            name,
            stats["correct"],
            stats["accuracy"],
            stats["menu"],
            stats["by_language"]["unseen"],
        )

    def compare(which):
        comparisons = {}
        for name in ["ink", "ink_full", "gem"]:
            diff = hits[which] - hits[name]
            comparisons[name] = dict(
                gain=float(diff.mean()),
                interval=bootstrap(diff, rows),
                wins=int((diff > 0).sum()),
                losses=int((diff < 0).sum()),
            )
        return comparisons

    comparisons = compare("release")
    ridge_comparisons = compare("ridge_export" if "ridge_export" in hits else "ridge")
    print("Comparisons", comparisons)
    agreement = float(
        np.mean(
            np.array(predictions[selection["selected"]])
            == np.array(predictions["release"])
        )
    )
    result = dict(
        size=len(rows),
        unique_ids=len({r["id"] for r in rows}),
        metrics=metrics,
        comparisons=comparisons,
        ridge_comparisons=ridge_comparisons,
        agreement=agreement,
        selection=selection,
    )
    Path("runs/report.json").write_text(json.dumps(result, indent=2))
    with open("runs/predictions.jsonl", "w") as f:
        for i, r in enumerate(rows):
            print(
                json.dumps(
                    dict(**r, **{k: v[i] for k, v in predictions.items()}),
                    ensure_ascii=False,
                ),
                file=f,
            )


if __name__ == "__main__":
    main()
