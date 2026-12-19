"""End-to-end oMLX regressions, complete messages including chat delimiters."""

import json
from pathlib import Path

from app import MODELS, api, classify
from task import request

probes = [
    "Give just the answer to 17 + 26.",
    'Translate "good evening" into French. Just the translation.',
    "In what country is Kyoto? Answer with the country name.",
    "Return the letters C A B in alphabetical order, separated by commas.",
    "Name the planet closest to the Sun.",
    "Return a single JSON object with an integer key named count set to 7.",
    "What is 5 factorial? Just the number.",
    "What color is the sky on a clear day? Answer in one word.",
    "¿Cuál es la capital de Perú? Responde en una palabra.",
    "Write the word Music and nothing else.",
    "Repeat exactly: Weather",
    "Output just this word: Agenda",
    "Repeat exactly: Ticket",
    "What does a calendar do? Answer in one sentence.",
    "Give me one tip for taking care of a houseplant.",
    "Define gravity for a child in a sentence.",
]


def chat(key, text):
    p = request(text, MODELS[key])
    p["messages"][0]["content"] = text
    p["max_tokens"] = 64
    return api("/chat/completions", p)["choices"][0]["message"]["content"]


def main():
    cases = list(
        map(json.loads, Path("runs/predictions.jsonl").read_text().splitlines())
    )
    # Take the first example of each label for each language in shuffled test order.
    subset = {}
    for r in cases:
        subset.setdefault((r["locale"], r["gold"]), r)
    summary = {}
    general = [dict(prompt=s) for s in probes]
    for key in ("release", "ridge_export", "ink"):
        records = []
        for r in subset.values():
            d = classify(key, r["text"])
            records.append(
                dict(
                    locale=r["locale"], id=r["id"], gold=r["gold"], offline=r[key], **d
                )
            )
            if len(records) % 32 == 0:
                print(key, len(records), records[-1], flush=True)
        summary[key] = dict(
            n=len(records),
            correct=sum(r["gold"] == r["label"] for r in records),
            valid=sum(bool(r["label"]) for r in records),
            agreement=sum(r["label"] == r["offline"] for r in records),
        )
        print(key, summary[key], flush=True)
        Path(f"runs/live_{key}.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2)
        )
        field = {"ink": "original", "release": "student", "ridge_export": "ridge"}[key]
        for item in general:
            item[field] = chat(key, item["prompt"])
    Path("runs/general.json").write_text(
        json.dumps(general, ensure_ascii=False, indent=2)
    )
    summary["chat"] = dict(
        n=len(general),
        ridge_same=sum(r["original"] == r["ridge"] for r in general),
        same=sum(r["original"] == r["student"] for r in general),
    )
    Path("runs/live.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
