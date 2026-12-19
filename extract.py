"""Collect real Gemma teacher logits and Inkling last hidden states with MLX."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from task import LABELS, prompt


def load(kind, path):
    from mlx_lm.utils import load_model

    if kind == "ink":
        from omlx.patches.inkling2 import apply_inkling2_patch

        assert apply_inkling2_patch()
    model, _ = load_model(Path(path))
    model.eval()
    return model


def token_ids(tok, kind, text):
    rendered = tok.apply_chat_template(
        [dict(role="user", content=text)],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
        reasoning_effort="none",
    )
    if kind == "ink":
        rendered += "<|message_model|><|content_text|>"
    return tok.encode(rendered, add_special_tokens=False)


def collect(kind, model, tok, seqs, batch):
    import mlx.core as mx
    from mlx_lm.models.gemma4_text import logit_softcap

    ids = [tok.encode(s, add_special_tokens=False) for s in LABELS]
    assert all(len(a) == 1 for a in ids)
    ids = mx.array([a[0] for a in ids])
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    data = []
    start = time.monotonic()
    for j in range(0, len(seqs), batch):
        chunk = [seqs[i] for i in order[j : j + batch]]
        width = max(map(len, chunk))
        # Right padding is always beyond the causal position being read.
        x = mx.array([s + [0] * (width - len(s)) for s in chunk])
        idx = (mx.arange(len(chunk)), mx.array([len(s) - 1 for s in chunk]))
        if kind == "ink":
            h = model.model(x, None, None, capture={})[idx]
            z = model.logits_from_hidden(h)
            raw = model.lm_head(h)
        else:
            lm = model.language_model
            h = lm.model(x)[idx]
            raw = (
                lm.model.embed_tokens.as_linear(h)
                if lm.tie_word_embeddings
                else lm.lm_head(h)
            )
            z = (
                logit_softcap(lm.final_logit_softcapping, raw)
                if lm.final_logit_softcapping
                else raw
            )
        other = z.at[:, ids].add(
            mx.full((len(chunk), len(LABELS)), -float("inf"), dtype=z.dtype)
        )
        res = dict(
            logits=z[:, ids], top=mx.argmax(z, axis=1), other=mx.max(other, axis=1)
        )
        if kind == "ink":
            res.update(hidden=h, raw=raw[:, ids])
        mx.eval(res)
        data.append({k: np.array(v.astype(mx.float32)) for k, v in res.items()})
        if j % (batch * 10) == 0 or j + batch >= len(seqs):
            done = j + len(chunk)
            print(
                f"{done}/{len(seqs)}  {done / (time.monotonic() - start):.1f} rows/s  width {width}  "
                f"peak {mx.get_peak_memory() / 1e9:.1f} GB",
                flush=True,
            )
    inverse = np.argsort(order)
    out = {k: np.concatenate([d[k] for d in data])[inverse] for k in data[0]}
    out["ids"] = np.array(ids)
    out["length"] = np.array(list(map(len, seqs)))
    assert all(np.isfinite(a).all() for a in out.values())
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["ink", "gem"])
    p.add_argument("splits", nargs="+")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int)
    p.add_argument("--detailed", action="store_true")
    p.add_argument("--path")
    p.add_argument("--name")
    args = p.parse_args()
    kind = args.kind
    path = args.path or "models/" + kind
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = load(kind, path)
    print("Loaded", path, flush=True)
    for split in args.splits:
        source = Path(f"data/{split}.jsonl").read_bytes()
        rows = list(map(json.loads, source.splitlines()))[: args.limit]
        seqs = [
            token_ids(
                tok,
                kind,
                r["text"]
                if split == "anchor"
                else prompt(r["text"], kind == "gem" or args.detailed),
            )
            for r in rows
        ]
        out = collect(kind, model, tok, seqs, args.batch)
        pred = out["logits"].argmax(1)
        print(
            "tokens",
            out["length"].mean(),
            "in menu",
            np.isin(out["top"], out["ids"]).mean(),
            flush=True,
        )
        if "gold" in rows[0]:
            print(
                split,
                "accuracy",
                np.mean([LABELS[i] == r["gold"] for i, r in zip(pred, rows)]),
                flush=True,
            )
        for i, r in enumerate(rows[:4]):
            print(
                r["text"],
                LABELS[pred[i]],
                repr(tok.decode([int(out["top"][i])])),
                flush=True,
            )
        name = args.name or kind + ("_full" if args.detailed else "")
        if args.limit:
            name += "_pilot"
        np.savez(
            f"runs/{name}_{split}.npz", **out, source=hashlib.sha256(source).hexdigest()
        )
        if kind == "gem" and not args.limit:
            with open(f"data/teacher_{split}.jsonl", "w") as f:
                for i, r in enumerate(rows):
                    print(
                        json.dumps(
                            dict(
                                id=r["id"],
                                locale=r["locale"],
                                label=LABELS[pred[i]],
                                logits=dict(zip(LABELS, out["logits"][i].tolist())),
                            ),
                            ensure_ascii=False,
                        ),
                        file=f,
                    )


if __name__ == "__main__":
    main()
