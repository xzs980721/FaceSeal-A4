"""Small CPU-only integration tests with generated textures and no checkpoints."""

import unittest, tempfile, json
from pathlib import Path
import numpy as np
from evaluation.report import compare, tables
from faceseal.verifier import release


class Mock:
    spatial = False

    def features(self, x):
        return np.tile(x.mean((0, 1)), 64) / 255, {"eyes": np.zeros(2)}

    def publish(self, x, profile):
        self.packet = release(self.features(x)[0][None], profile)[0]
        return x, self.packet

    def measure(self, x):
        return self.features(x)[0], self.packet * 40.0 - 20.0


class Workflow(unittest.TestCase):
    def test_stats(self):
        a = dict(
            key=np.array(["a", "b"]),
            pid=np.array(["1", "2"]),
            regions=np.ones((2, 3), bool),
            target=np.ones((2, 3), bool),
        )
        b = dict(a, regions=np.zeros((2, 3), bool))
        row = compare(a, b, 50)[0]
        self.assertEqual((row["delta_pp"], row["p"], row["mcnemar"]), (100, 0.5, 0.5))
        with self.assertRaises(ValueError):
            compare(a, dict(b, key=np.array(["b", "b"])))
        with tempfile.TemporaryDirectory() as tmp:
            tables({"1": {"sample": {"score": 1.0}}}, Path(tmp) / "tables")
            self.assertTrue((Path(tmp) / "tables/results.tex").exists())

    def test_train(self):
        try:
            import torch
        except ImportError:
            self.skipTest("install requirements-full.txt")
        from PIL import Image
        from tools.build_cache import build, REGIONS
        from evaluation.benchmark import Spatial, readout
        from evaluation.ablate import split, fit_arm, MODES
        from training.train import synth_multi_for_subset, train_coedit_net

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            edits = []
            for j, name in enumerate(REGIONS):
                Image.new(
                    "RGB", (256, 256), tuple(200 if i == j else 0 for i in range(3))
                ).save(root / (name + ".png"))
                edits.append(dict(region=name, image=name + ".png", mask="mask.png"))
            Image.new("L", (256, 256), 255).save(root / "mask.png")
            for i, kind in enumerate(["fit"] * 5 + ["CAL"] * 2 + ["single", "multi"]):
                Image.new("RGB", (256, 256), (20 + i, 10, 30)).save(root / f"{i}.png")
                rows.append(
                    dict(
                        pid=str(i),
                        fold=i % 5,
                        source=f"{i}.png",
                        split=kind,
                        edits=[] if kind == "CAL" else edits,
                    )
                )
            manifest = root / "rows.jsonl"
            manifest.write_text("\n".join(map(json.dumps, rows)))
            build(manifest, root / "data", Mock())
            args = split(root / "data")
            for mode in MODES:
                self.assertEqual(fit_arm(mode, *args, 20261119, 2).shape, (11, 3))
            self.assertEqual(np.load(root / "data/multi.npz")["target"].sum(), 12)
            rng = np.random.default_rng(42)
            x = rng.random((15, 192), dtype=np.float32)
            y = np.tile(np.eye(3, dtype=bool), (5, 1))
            u = x[:5]
            xm, ym = synth_multi_for_subset(
                x, y, np.repeat(np.arange(5), 3), u, np.arange(5)
            )
            scorer, _ = train_coedit_net(x, y, xm, ym, u, x, hidden_dim=32)
            self.assertEqual(scorer(x).shape, (15, 3))

            class Dummy:
                def embed(self, image):
                    return image

                def detect(self, image):
                    return image[:, :, 0] / 255

            build(manifest, root / "spatial", Spatial(Dummy()))
            for head in ("32", "cnn"):
                r = readout(*split(root / "spatial"), head, steps=2, epochs=1)
                self.assertEqual(r.shape, (11, 3))
