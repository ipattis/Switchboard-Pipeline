"""Publish just the scores needed by the local training example explorer."""

import json
from pathlib import Path

import numpy as np

from fit import cap, dataset, read
from task import LABELS


def main():
    source = dataset("train")
    student = read("ink", "train")
    scores = {"gem": read("gem", "train")["logits"], "ink": student["logits"]}
    for key in ["lora", "ridge"]:
        delta = np.load(f"runs/{key}_effective.npy")
        scores[key] = cap(student["raw"] + student["hidden"] @ delta)
    result = [
        dict(
            **r, **{k: z[i].round(4).astype(float).tolist() for k, z in scores.items()}
        )
        for i, r in enumerate(source)
    ]
    Path("runs/training_view.json").write_text(
        json.dumps(
            dict(labels=LABELS, rows=result), ensure_ascii=False, separators=(",", ":")
        )
    )


if __name__ == "__main__":
    main()
