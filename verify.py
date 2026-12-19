"""Byte-compare all checkpoint weights except the 16 explicitly edited rows."""

import hashlib
import json
import struct
import sys
from pathlib import Path

from tokenizers import Tokenizer

from task import LABELS, MODEL


def header(path):
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n))


def compare(original, candidate, spans):
    assert original.stat().st_size == candidate.stat().st_size
    end = original.stat().st_size
    digest = hashlib.sha256()
    with original.open("rb") as a, candidate.open("rb") as b:
        for start, stop in sorted(spans) + [(end, end)]:
            assert a.tell() <= start
            while a.tell() < start:
                length = min(8 * 1024**2, start - a.tell())
                data = b.read(length)
                assert a.read(length) == data, (original.name, start)
                digest.update(data)
            if start != end:
                data = b.read(stop - start)
                if "weight" in spans[start, stop]:
                    assert a.read(stop - start) != data
                else:
                    a.seek(stop)
                digest.update(data)
    return digest.hexdigest()


def verify(target):
    base = Path("models/ink")
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    ids = [tok.token_to_id(s) for s in LABELS]
    index = json.loads((base / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    name = index["lm_head.weight"]
    assert {p.name for p in base.glob("*.safetensors")} == {
        p.name for p in target.glob("*.safetensors")
    }
    for p in base.iterdir():
        if p.name != "README.md" and p.suffix != ".safetensors":
            assert (target / p.name).read_bytes() == p.read_bytes(), p.name
    hashes = {}
    for path in sorted(base.glob("*.safetensors")):
        spans = {}
        if path.name == name:
            off, metadata = header(path)
            for key in ("lm_head.weight", "lm_head.scales", "lm_head.biases"):
                spec = metadata[key]
                lo, hi = spec["data_offsets"]
                row = (hi - lo) // spec["shape"][0]
                for token in ids:
                    start = off + lo + token * row
                    spans[start, start + row] = key
        hashes[path.name] = compare(path, target / path.name, spans)
    assert (
        hashes[name]
        == json.loads((target / "switchboard.json").read_text())["shard_sha256"]
    )
    print(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("release") / MODEL)
