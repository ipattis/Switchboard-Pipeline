import json
import unittest
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from dataset import normalize
from evaluate import bootstrap
from extract import token_ids
from fit import dataset, optimize, softmax
from task import LABELS, request


class TestPipeline(unittest.TestCase):
    def test_partitions(self):
        texts = set()
        ids = set()
        for split, n in [("train", 3072), ("dev", 768), ("test", 2304)]:
            rows = dataset(split)
            self.assertEqual(len(rows), n)
            for row in rows:
                self.assertEqual("gold" in row, split != "train")
                key = normalize(row["text"])
                self.assertNotIn(key, texts)
                texts.add(key)
                self.assertNotIn(row["id"], ids)
            ids.update(row["id"] for row in rows)

    def test_response_start(self):
        for name in ("ink", "gem"):
            tok = AutoTokenizer.from_pretrained("models/" + name, local_files_only=True)
            msg = request("How is the weather?", detailed=name == "gem")["messages"][0]
            seq = token_ids(tok, name, msg["content"])
            for label in LABELS:
                self.assertEqual(len(tok.encode(label, add_special_tokens=False)), 1)
                if name == "ink":
                    rendered = tok.apply_chat_template(
                        [msg, dict(role="assistant", content=label)],
                        tokenize=False,
                        reasoning_effort="none",
                    )
                    suffix = "<|end_message|><|content_model_end_sampling|>"
                    self.assertEqual(tok.decode(seq) + label + suffix, rendered)
                else:
                    self.assertTrue(
                        tok.decode(seq).endswith("<|channel>thought\n<channel|>")
                    )

    @unittest.skipUnless(
        Path("data/teacher_train.jsonl").exists(), "Needs Gemma logits"
    )
    def test_teacher_records(self):
        teacher = dataset("teacher_train")
        rows = dataset("train")
        self.assertEqual(len(rows), len(teacher))
        with np.load("runs/gem_train.npz") as archive:
            for r, t, logits in zip(rows, teacher, archive["logits"], strict=True):
                self.assertEqual((r["locale"], r["id"]), (t["locale"], t["id"]))
                self.assertEqual(t["label"], LABELS[logits.argmax()])
                self.assertEqual(t["logits"], dict(zip(LABELS, logits.tolist())))

    @unittest.skipUnless(
        Path("runs/ridge_export_test.npz").exists(), "Needs both releases"
    )
    def test_reloaded_results(self):
        rows = dataset("test")
        cases = list(
            map(json.loads, Path("runs/predictions.jsonl").read_text().splitlines())
        )
        y = np.array([LABELS.index(r["gold"]) for r in rows])
        for name in ("ink", "ink_full", "gem", "release", "ridge_export"):
            with np.load(f"runs/{name}_test.npz") as d:
                actual = d["ids"][y] == d["top"]
                self.assertEqual(actual.tolist(), [r[name] == r["gold"] for r in cases])

    def test_optimizer(self):
        rng = np.random.default_rng(35)
        x = rng.normal(size=(128, 24)).astype("f")
        w = rng.normal(size=(24, 4)).astype("f")
        teacher = softmax(x @ w)
        _, a, b = list(optimize(x, np.zeros_like(teacher), teacher, 4, 50))[-1]
        self.assertGreater(np.mean((x @ a @ b).argmax(1) == teacher.argmax(1)), 0.92)

    def test_bootstrap(self):
        self.assertEqual(
            bootstrap(np.ones(3), [{"id": 1}, {"id": 1}, {"id": 2}]), [1, 1]
        )

    @unittest.skipUnless(Path("runs/report.json").exists(), "Requires final report")
    def test_predictions(self):
        report = json.loads(Path("runs/report.json").read_text())
        predictions = list(
            map(json.loads, Path("runs/predictions.jsonl").read_text().splitlines())
        )
        self.assertEqual(len(predictions), report["size"])
        for name, metric in report["metrics"].items():
            self.assertEqual(
                sum(r[name] == r["gold"] for r in predictions), metric["correct"]
            )
        self.assertGreater(report["comparisons"]["ink"]["gain"], 0)
        self.assertGreater(report["agreement"], 0.98)


if __name__ == "__main__":
    unittest.main()
