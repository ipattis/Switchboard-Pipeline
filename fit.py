"""Fit only the 16 vocabulary rows. No benchmark answer from train goes into a loss."""

import hashlib
import json
from pathlib import Path

import numpy as np

from task import LABELS


def dataset(split):
    return list(map(json.loads, Path(f"data/{split}.jsonl").read_text().splitlines()))


def read(name, split):
    with np.load(f"runs/{name}_{split}.npz") as archive:
        d = dict(archive)
    assert (
        d["source"]
        == hashlib.sha256(Path(f"data/{split}.jsonl").read_bytes()).hexdigest()
    )
    assert len(d["logits"]) == len(dataset(split))
    return d


def gold(split):
    return np.array([LABELS.index(r["gold"]) for r in dataset(split)])


def softmax(z):
    ex = np.exp(z - z.max(1, keepdims=True))
    return ex / ex.sum(1, keepdims=True)


def cap(x):
    return 30 * np.tanh(x / 30)


def scores(logits, other, y):
    pred = logits.argmax(1)
    hit = pred == y
    valid = logits.max(1) > other
    return dict(
        accuracy=float(np.mean(hit & valid)),
        menu=float(np.mean(hit)),
        valid=float(np.mean(valid)),
        nll=float(-np.log(softmax(logits)[np.arange(len(y)), y] + 1e-20).mean()),
    )


def optimize(x, z, target, rank, epochs=160):
    """Adam on a rank-r residual BA, with CE through Inkling's logit softcap."""
    rng = np.random.default_rng(19)
    a = rng.normal(0, 0.05, (x.shape[1], rank)).astype("f")
    b = np.zeros((rank, z.shape[1]), "f")
    ma, va, mb, vb = [np.zeros_like(p) for p in (a, a, b, b)]
    for t in range(1, epochs + 1):
        mid = x @ a
        update = mid @ b
        logits = cap(z + update)
        grad = (
            (softmax(logits) - target) * (1 - (logits / 30) ** 2) + 0.001 * update
        ) / len(x)
        da = x.T @ (grad @ b.T)
        db = mid.T @ grad
        for p, g, m, v in ((a, da, ma, va), (b, db, mb, vb)):
            m[:] = 0.9 * m + 0.1 * g
            v[:] = 0.999 * v + 0.001 * g * g
            p -= 0.035 * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
        if t in (20, 50, 100, epochs):
            yield t, a.copy(), b.copy()


def main():
    train = read("ink", "train")
    dev = read("ink", "dev")
    teacher = read("gem", "train")["logits"]
    assert all("gold" not in r for r in dataset("train"))
    anchors = read("ink", "anchor")["hidden"]
    y = gold("dev")
    h = train["hidden"]
    z = train["raw"]
    # Force each update to be orthogonal to ordinary chat starts.
    q, s, _ = np.linalg.svd(anchors.astype("d").T, full_matrices=False)
    q = q[:, s > s[0] * 1e-6].astype("f")

    def project(a):
        return a - q @ (q.T @ a)

    residual = project(h.T).T
    scale = float(np.linalg.norm(residual, axis=1).mean())
    x = residual / scale
    print(
        "Scale",
        scale,
        "anchor rank",
        q.shape[1],
        "baseline",
        scores(dev["logits"], dev["other"], y),
        flush=True,
    )
    print(
        "Teacher dev",
        scores(read("gem", "dev")["logits"], read("gem", "dev")["other"], y),
    )
    print(
        "Teacher top labels",
        dict(
            zip(LABELS, np.bincount(teacher.argmax(1), minlength=len(LABELS)).tolist())
        ),
    )
    winners = {}
    trials = []

    def consider(method, params, delta):
        delta = project(delta) / scale
        logits = cap(dev["raw"] + dev["hidden"] @ delta)
        stats = scores(logits, dev["other"], y)
        record = dict(
            method=method,
            params=params,
            **stats,
            norm=float(np.linalg.norm(delta)),
            anchor_max=float(np.abs(anchors @ delta).max()),
        )
        trials.append(record)
        key = (record["accuracy"], -record["nll"])
        if method not in winners or key > winners[method][0]:
            winners[method] = (key, record, delta)
            print("Improved", record, flush=True)

    # Solve ridge on the residual needed for a fixed teacher-winner margin.
    winner = np.eye(len(LABELS), dtype="f")[teacher.argmax(1)]
    gram = x.T @ x
    for lam in (0.01, 0.1, 1.0, 10.0, 100.0):
        matrix = gram + lam * np.eye(len(gram), dtype="f")
        # Projected residual targets keep the mean logit near its original value.
        centered = z - z.mean(1, keepdims=True)
        rhs = x.T @ np.concatenate(
            [winner - 1 / len(LABELS), centered, np.ones((len(x), 1), "f")], 1
        )
        sol = np.linalg.solve(matrix, rhs)
        for margin in (10, 20, 30):
            for blend in (0.25, 0.5, 0.75, 1.0):
                for boost in (0, 6, 12, 18, 24):
                    d = (
                        blend * (margin * sol[:, :16] - sol[:, 16:32])
                        + boost * sol[:, 32:]
                    )
                    consider(
                        "ridge",
                        dict(lam=lam, margin=margin, blend=blend, boost=boost),
                        d,
                    )
    # A shared offset raises the menu over free-form completions. Fit it on
    # the routing examples only, still projecting away unrelated contexts.
    offset = np.linalg.solve(gram + np.eye(len(gram), dtype="f"), x.sum(0)[:, None])
    # Rank-one comparison: only shifts label preferences in routing contexts.
    # Unlike the other fits, it cannot learn a separate direction for each intent.
    bias = np.zeros((1, len(LABELS)), dtype="f")
    feature = x @ offset
    for step in range(1, 401):
        probabilities = softmax((z + feature @ bias) / 3)
        bias -= 5 * (feature.T @ (probabilities - winner)) / len(z)
        if step in (20, 50, 100, 200, 400):
            for boost in (0, 6, 12):
                consider("bias", dict(step=step, boost=boost), offset @ (bias + boost))
    for rank in (4, 8, 16):
        for temp in (1.0, 2.0):
            target = softmax(teacher / temp)
            for epoch, a, b in optimize(x, z, target, rank):
                for mix in (0.5, 1.0, 1.5):
                    for boost in (0, 6, 12, 18):
                        consider(
                            "lora",
                            dict(
                                rank=rank, temp=temp, epoch=epoch, mix=mix, boost=boost
                            ),
                            mix * a @ b + boost * offset,
                        )
    best = max(winners.values(), key=lambda item: item[0])[1]
    for method, (_, rec, d) in winners.items():
        np.save(f"runs/{method}.npy", d)
    Path("runs/trials.json").write_text(json.dumps(trials, indent=2))
    Path("runs/selection.json").write_text(
        json.dumps(
            dict(
                selected=best["method"], winners={k: v[1] for k, v in winners.items()}
            ),
            indent=2,
        )
    )
    print("Selection", best)


if __name__ == "__main__":
    main()
