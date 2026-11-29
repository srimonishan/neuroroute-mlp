"""Unit tests for the controlled training loop (Member 3)."""

import unittest

import numpy as np

from src.models import MLP
from src.optimizers import OPTIMIZERS, get_optimizer
from src.training import evaluate, iterate_minibatches, train


def _toy_split(seed, n=120, d=60, classes=20):
    """Small learnable dataset: the label is the argmax of the first `classes` features."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = np.argmax(X[:, :classes], axis=1)
    return X, y


class TestMiniBatches(unittest.TestCase):
    def test_batches_cover_every_sample_once_and_keep_last_partial_batch(self):
        batches = iterate_minibatches(130, 64, np.random.default_rng(0))
        self.assertEqual([len(b) for b in batches], [64, 64, 2])
        np.testing.assert_array_equal(np.sort(np.concatenate(batches)), np.arange(130))

    def test_same_seed_gives_identical_batch_order(self):
        a = iterate_minibatches(500, 64, np.random.default_rng(42))
        b = iterate_minibatches(500, 64, np.random.default_rng(42))
        c = iterate_minibatches(500, 64, np.random.default_rng(43))
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        self.assertFalse(np.array_equal(np.concatenate(a), np.concatenate(c)))


class TestTrain(unittest.TestCase):
    def setUp(self):
        self.X_tr, self.y_tr = _toy_split(1)
        self.X_va, self.y_va = _toy_split(2, n=60)

    def _run(self, name, w0, model, lr=0.01, epochs=6, seed=42):
        model.set_weights(w0)
        opt = get_optimizer(name, model.parameters(), lr=lr)
        return train(model, opt, self.X_tr, self.y_tr, self.X_va, self.y_va,
                     epochs=epochs, batch_size=16, seed=seed)

    def test_every_optimizer_sees_the_same_batches(self):
        """Spy on the batches each optimizer run receives via model.forward."""
        model = MLP(seed=3)
        w0 = model.get_weights()
        seen = {}
        original_forward = model.forward
        for name in OPTIMIZERS:
            calls = []

            def spy(X, _calls=calls):
                if model.training:
                    _calls.append(X[:, 0].copy())
                return original_forward(X)

            model.forward = spy
            self._run(name, w0, model, epochs=2)
            seen[name] = calls
        model.forward = original_forward

        reference = seen["sgd"]
        for name, calls in seen.items():
            with self.subTest(optimizer=name):
                self.assertEqual(len(calls), len(reference))
                for a, b in zip(calls, reference):
                    np.testing.assert_array_equal(a, b)

    def test_history_metrics_and_timing_are_recorded(self):
        model = MLP(seed=3)
        result = self._run("adam", model.get_weights(), model)
        self.assertEqual([r.epoch for r in result.history], list(range(1, 7)))
        for r in result.history:
            self.assertTrue(np.isfinite(r.train_loss) and np.isfinite(r.val_loss))
            self.assertTrue(0.0 <= r.val_acc <= 1.0)
            self.assertGreater(r.epoch_time_s, 0.0)
        self.assertLess(result.history[-1].train_loss, result.history[0].train_loss)

    def test_best_checkpoint_is_earliest_best_val_epoch_and_is_restored(self):
        model = MLP(seed=3)
        result = self._run("sgd", model.get_weights(), model, lr=0.05, epochs=8)
        accs = [r.val_acc for r in result.history]
        self.assertEqual(result.best_epoch, int(np.argmax(accs)) + 1)  # argmax = first max
        self.assertEqual(result.best_val_acc, max(accs))

        # The model now holds the best checkpoint, which reproduces its val accuracy
        _, acc = evaluate(model, self.X_va, self.y_va)
        self.assertEqual(acc, result.best_val_acc)
        for name, arr in result.best_weights.items():
            np.testing.assert_array_equal(model.get_weights()[name], arr)

    def test_same_start_and_seed_reproduce_identical_history(self):
        model = MLP(seed=3)
        w0 = model.get_weights()
        a = self._run("momentum", w0, model)
        b = self._run("momentum", w0, model)
        strip = lambda h: [(r.train_loss, r.val_loss, r.val_acc) for r in h]
        self.assertEqual(strip(a.history), strip(b.history))


if __name__ == "__main__":
    unittest.main()
