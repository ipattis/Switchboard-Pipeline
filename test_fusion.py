"""Small Metal round trip using the actual export writer."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch as replace

import mlx.core as mx
import numpy as np

from export import KEYS, SHARD, materialize, patch, quantize, read_head

with TemporaryDirectory() as root:
    path = Path(root)
    base = path / "base"
    base.mkdir()
    w = mx.random.normal((48, 2304)).astype(mx.bfloat16)
    mx.save_safetensors(
        str(path / SHARD), dict(zip(KEYS, mx.quantize(w, group_size=64, bits=8)))
    )
    (base / SHARD).write_bytes((path / SHARD).read_bytes())
    ids = np.array([4, 5, 23, 10], dtype=np.int32)
    idx = np.arange(48, dtype=np.int32)
    values = materialize(read_head(path, idx))
    parts = quantize(values[ids], np.ones((2304, len(ids)), "f") * 0.2)
    with replace("export.BASE", base):
        patch(path, ids, parts)
    got = materialize(read_head(path, idx))
    assert np.array_equal(np.where(np.any(values != got, axis=1))[0], np.sort(ids))
    assert np.array_equal(got[ids], materialize(parts))
    print("Quantized safetensors round trip passed.")
