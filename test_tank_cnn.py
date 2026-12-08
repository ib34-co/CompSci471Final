"""
test_tank_cnn.py - correctness tests for the Tank CNN project.

Run:   python -m unittest -v test_tank_cnn      (or:  python -m pytest -v)

They check the math and the pipeline, not just "it runs":
  * layer output sizes match (W - K + 2P) / S + 1
  * the decision really equals sum(filter votes) + bias (what the heatmaps draw)
  * the 70/15/15 split has the right sizes, is balanced, and never leaks
  * ROC / AUC math on cases with a known answer
  * training lowers the loss; a saved model reloads with identical predictions
"""

import os
import random
import tempfile
import unittest

import numpy as np
import torch

import tank_cnn
import visualize
from make_report_figures import roc, pr_and_thresholds

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def seed(s=0):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def conv_out(w, k, p, s):
    return (w - k + 2 * p) // s + 1


class TestArchitecture(unittest.TestCase):
    def setUp(self):
        seed()
        self.model = tank_cnn.TankCNN().eval()

    def test_layer_sizes_match_formula(self):
        x = torch.rand(2, 3, 64, 64)
        f = self.model.features
        h1 = f[2](f[1](f[0](x)))
        h2 = f[5](f[4](f[3](h1)))
        exp1 = conv_out(64, 5, 2, 2) // 2            # conv 5x5 s2 p2 -> 32, pool -> 16
        exp2 = conv_out(exp1, 3, 1, 1) // 2          # conv 3x3 s1 p1 -> 16, pool -> 8
        self.assertEqual(tuple(h1.shape), (2, 8, exp1, exp1))
        self.assertEqual(tuple(h2.shape), (2, 16, exp2, exp2))
        self.assertEqual(tuple(f(x).shape), (2, 16, 1, 1))   # global max pool
        self.assertEqual(tuple(self.model(x).shape), (2,))   # one score per image

    def test_parameter_count(self):
        # conv1: 8*3*5*5+8 = 608, conv2: 16*8*3*3+16 = 1168, linear: 16+1 = 17
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 608 + 1168 + 17)

    def test_works_at_other_image_sizes(self):
        self.assertEqual(tuple(self.model(torch.rand(1, 3, 128, 128)).shape), (1,))

    def test_relu_outputs_never_negative(self):
        f = self.model.features
        self.assertGreaterEqual(f[1](f[0](torch.randn(1, 3, 64, 64))).min().item(), 0.0)

    def test_score_equals_sum_of_filter_votes(self):
        """The heatmaps are only honest if score = sum(votes) + bias exactly."""
        img = torch.rand(3, 64, 64)
        r = visualize.analyze(self.model, img)
        with torch.no_grad():
            logit = self.model(img.unsqueeze(0)).item()
        self.assertAlmostEqual(r["votes"].sum() + r["bias"], logit, places=4)
        self.assertAlmostEqual(r["score"], logit, places=4)


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = tank_cnn.load_dataset(DATA)

    def test_counts_and_labels(self):
        labels = [s[1] for s in self.samples]
        self.assertEqual(len(labels), 40)
        self.assertEqual(sum(labels), 20)                         # 20 tanks
        for img, label, name in self.samples:                     # label matches folder
            self.assertEqual(label, 0 if name.startswith("not_tank") else 1)

    def test_images_are_normalized(self):
        img = self.samples[0][0]
        self.assertEqual(tuple(img.shape), (3, 64, 64))
        self.assertGreaterEqual(img.min().item(), 0.0)
        self.assertLessEqual(img.max().item(), 1.0)

    def test_split_sizes_balance_and_no_overlap(self):
        seed(471)
        tr, va, te = tank_cnn.split_dataset(self.samples)
        self.assertEqual((len(tr), len(va), len(te)), (28, 6, 6))
        for part in (tr, va, te):
            self.assertEqual(sum(s[1] for s in part), len(part) // 2)  # half tanks
        names = [set(s[2] for s in p) for p in (tr, va, te)]
        self.assertFalse(names[0] & names[1] or names[0] & names[2] or names[1] & names[2])

    def test_grouped_split_never_leaks_copies(self):
        """Augmented copies (<photo>__<n>) of one photo must stay in one split."""
        fake = [(torch.zeros(3, 8, 8), lab, f"{p}__{i:02d}.png")
                for lab, photos in ((1, ["T1", "T2", "T3", "T4", "T5", "T6"]),
                                    (0, ["A1", "A2", "A3", "A4", "A5", "A6", "A7"]))
                for p in photos for i in range(5)]
        seed(1)
        parts = tank_cnn.split_dataset(fake)
        groups = [set(tank_cnn.source_of(s[2]) for s in p) for p in parts]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        self.assertEqual(sum(len(p) for p in parts), len(fake))


class TestMetrics(unittest.TestCase):
    def test_auc_known_cases(self):
        y = [1, 1, 0, 0]
        self.assertAlmostEqual(roc(y, [0.9, 0.8, 0.2, 0.1])[2], 1.0)   # perfect
        self.assertAlmostEqual(roc(y, [0.1, 0.2, 0.8, 0.9])[2], 0.0)   # perfectly reversed
        self.assertAlmostEqual(roc(y, [0.5, 0.5, 0.5, 0.5])[2], 0.5)   # no information

    def test_precision_recall_table(self):
        _, table = pr_and_thresholds([1, 1, 0, 0], [0.9, 0.6, 0.7, 0.1], thresholds=(0.5, 0.8))
        t5, t8 = table
        self.assertEqual((t5["TP"], t5["FP"], t5["FN"]), (2, 1, 0))
        self.assertAlmostEqual(t5["precision"], 2 / 3)
        self.assertEqual((t8["TP"], t8["FP"], t8["FN"]), (1, 0, 1))
        self.assertAlmostEqual(t8["recall"], 0.5)


class TestTraining(unittest.TestCase):
    def test_training_lowers_loss_and_model_reloads(self):
        seed(471)
        samples = tank_cnn.load_dataset(DATA)
        tr, va, _ = tank_cnn.split_dataset(samples)
        model = tank_cnn.TankCNN()
        x, y = tank_cnn.to_tensors(tr)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        with torch.no_grad():
            before = loss_fn(model(x), y).item()
        tank_cnn.train(model, (x, y), tank_cnn.to_tensors(va), epochs=15, lr=0.005, batch_size=4)
        model.eval()
        with torch.no_grad():
            after = loss_fn(model(x), y).item()
        self.assertLess(after, before)

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.pt")
            tank_cnn.save_model(model, path)
            again = tank_cnn.load_model(path)
            with torch.no_grad():
                self.assertTrue(torch.allclose(model(x), again(x)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
