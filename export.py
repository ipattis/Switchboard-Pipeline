"""Fuse a learned readout into a standalone copy, preserving every other row."""

import hashlib
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

from fit import cap, gold, read, scores
from task import MODEL, ROUTES, prompt, request

BASE = Path("models/ink")
SHARD = json.loads((BASE / "model.safetensors.index.json").read_text())["weight_map"][
    "lm_head.weight"
]
KEYS = ["lm_head." + k for k in ("weight", "scales", "biases")]


def read_head(path, ids):
    tensors = mx.load(str(path / SHARD))
    return [mx.contiguous(tensors[k][mx.array(ids)]) for k in KEYS]


def materialize(parts):
    return np.array(mx.dequantize(*parts, group_size=64, bits=8).astype(mx.float32))


def quantize(base, delta):
    w = mx.array(base + delta.T).astype(mx.bfloat16)
    return mx.quantize(w, group_size=64, bits=8)


def patch(path, ids, parts):
    # Safetensors data rows are contiguous. Write only to the independent clone.
    assert not (BASE / SHARD).samefile(path / SHARD)
    with (path / SHARD).open("r+b") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(length))
        for key, arr in zip(KEYS, parts):
            spec = header[key]
            assert spec["dtype"] == ("U32" if arr.dtype == mx.uint32 else "BF16")
            start, end = spec["data_offsets"]
            stride = (end - start) // spec["shape"][0]
            raw = np.array(arr.view(mx.uint8))
            for token, bytes_ in zip(ids, raw):
                assert len(bytes_.tobytes()) == stride and 0 <= token < spec["shape"][0]
                f.seek(8 + length + start + stride * int(token))
                f.write(bytes_.tobytes())


def clone(src, dst):
    if dst.exists():
        raise FileExistsError(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        subprocess.run(["/bin/cp", "-cR", str(src), str(dst)], check=True)
    else:
        shutil.copytree(src, dst)


def main():
    selection = json.loads(Path("runs/selection.json").read_text())
    dev = read("ink", "dev")
    ids = dev["ids"]
    base = materialize(read_head(BASE, ids))
    results = {}
    for method in selection["winners"]:
        parts = quantize(base, np.load(f"runs/{method}.npy"))
        fused = materialize(parts)
        effective = (fused - base).T
        np.save(f"runs/{method}_effective.npy", effective)
        z = dev["raw"] + dev["hidden"] @ effective
        results[method] = scores(cap(z), dev["other"], gold("dev"))
    print("Requantized dev", results)
    method = max(results, key=lambda k: (results[k]["accuracy"], -results[k]["nll"]))
    selection.update(selected=method, quantized_dev=results)
    output = MODEL
    if sys.argv[1:] == ["--ridge"]:
        method = "ridge"
        output = MODEL + "-Ridge"
        selection.update(
            selected=method, selection_reason="Second export for follow-up comparison"
        )
    dst = Path("release") / output
    tmp = dst.with_name("." + output + ".partial")
    if dst.exists():
        raise FileExistsError(dst)
    clone(BASE, tmp)
    parts = quantize(base, np.load(f"runs/{method}.npy"))
    patch(tmp, ids, parts)
    np.testing.assert_array_equal(materialize(read_head(tmp, ids)), materialize(parts))
    np.testing.assert_array_equal(materialize(read_head(BASE, ids)), base)
    assert np.all(np.linalg.norm(materialize(parts) - base, axis=1) > 0)
    with (tmp / SHARD).open("rb") as f:
        selection["shard_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    info = json.dumps(selection, indent=2)
    (tmp / "switchboard.json").write_text(info)
    shutil.copyfile("data/Apache-2.0.txt", tmp / "LICENSE")
    (tmp / "example-request.json").write_text(
        json.dumps(
            request("明日の朝六時に起こして。", output), ensure_ascii=False, indent=2
        )
    )
    (tmp / "README.md").write_text(
        "# Inkling 2 Mini · Switchboard\n\nModified local checkpoint. "
        f"Fused {method} update on 16 vocabulary rows for multilingual intent classification. "
        "Teacher: mlx-community/gemma-4-26B-A4B-it-4bit. Inputs adapted from Amazon MASSIVE 1.1 "
        "(CC BY 4.0). See WSP_demo for the prompt, evaluation and limitations.\n\n"
        "Use temperature 0, thinking_budget 0 and reasoning effort none. Paste this user message and replace the last line with your request. "
        "The expected answer here is Alarm. For the OpenAI-compatible oMLX API, use the included example-request.json.\n\n"
        + "```\n"
        + prompt("明日の朝六時に起こして。")
        + "\n```\n\n"
        + "\n".join(
            f"- **{label}** — {description}"
            for label, (_, description) in ROUTES.items()
        )
        + "\n\nThis is a closed set. Unrelated or ambiguous text can receive a wrong route. "
        "Outputs are suggestions only. No actions are executed. The original tokenizer and architecture are unchanged.\n\n"
        "## Original model card\n\n" + (BASE / "README.md").read_text()
    )
    tmp.rename(dst)
    Path(
        "runs/selection.json" if output == MODEL else "runs/ridge_selection.json"
    ).write_text(info)
    print("Exported", dst, method)


if __name__ == "__main__":
    main()
