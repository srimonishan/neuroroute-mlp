"""Unit tests for the from-scratch optimizers (Member 3)."""

import math
import unittest

import numpy as np

from src.models import MLP
from src.optimizers import OPTIMIZERS, Adam, get_optimizer


def _single_weight(start=1.0):
    """One trainable weight and its gradient buffer, shaped like model.parameters()."""
    return np.array([start], dtype=np.float64), np.zeros(1, dtype=np.float64)


class TestHandCalculation(unittest.TestCase):
    """w0 = 1.0, constant g = 0.5, lr = 0.1, two steps."""

    LR, G, EPS = 0.1, 0.5, 1e-8

    def _hand_values(self):
        """Work out each update rule by hand with plain Python floats."""
        lr, g, eps = self.LR, self.G, self.EPS
        out = {}

        w = 1.0
        for _ in range(2):
            w -= lr * g
        out["sgd"] = w

        w, v = 1.0, 0.0
        for _ in range(2):
            v = 0.9 * v + g
            w -= lr * v
        out["momentum"] = w

        w, G = 1.0, 0.0
        for _ in range(2):
            G += g * g
            w -= lr * g / (math.sqrt(G) + eps)
        out["adagrad"] = w

        w, s = 1.0, 0.0
        for _ in range(2):
            s = 0.9 * s + 0.1 * g * g
            w -= lr * g / (math.sqrt(s) + eps)
        out["rmsprop"] = w

        w, m, v = 1.0, 0.0, 0.0
        for t in (1, 2):
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            m_hat, v_hat = m / (1 - 0.9 ** t), v / (1 - 0.999 ** t)
            w -= lr * m_hat / (math.sqrt(v_hat) + eps)
        out["adam"] = w
        return out

    def test_two_step_hand_calculation(self):
        hand = self._hand_values()
        # Monishan's hand-worked expectations after step two
        expected = {
            "sgd": 0.90,
            "momentum": 0.855,
            "adagrad": 0.8293,
            "rmsprop": 0.4544,
            "adam": 0.80,
        }
        for name in OPTIMIZERS:
            param, grad = _single_weight()
            opt = get_optimizer(name, [(param, grad)], lr=self.LR)
            for _ in range(2):
                grad[...] = self.G
                opt.step()
            with self.subTest(optimizer=name):
                self.assertAlmostEqual(param[0], hand[name], places=12)
                self.assertAlmostEqual(param[0], expected[name], places=4)


class TestBowl(unittest.TestCase):
    def test_every_optimizer_moves_towards_minimum(self):
        """Loss = w^2 (gradient 2w): |w| must shrink from w0 = 3.0."""
        lrs = {"sgd": 0.1, "momentum": 0.05, "adagrad": 0.5, "rmsprop": 0.05, "adam": 0.1}
        for name, lr in lrs.items():
            param, grad = _single_weight(3.0)
            opt = get_optimizer(name, [(param, grad)], lr=lr)
            for _ in range(200):
                grad[...] = 2.0 * param
                opt.step()
            with self.subTest(optimizer=name):
                self.assertLess(abs(param[0]), 0.1, msg=f"{name} ended at w={param[0]}")


class TestInPlace(unittest.TestCase):
    def test_step_updates_model_arrays_in_place(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(8, 60))
        y = rng.integers(0, 20, size=8)
        for name in OPTIMIZERS:
            model = MLP(seed=1)
            ids_before = [id(p) for p, _ in model.parameters()]
            w_before = model.get_weights()

            opt = get_optimizer(name, model.parameters(), lr=0.01)
            model.zero_grad()
            model.compute_loss(model.forward(X), y)
            model.backward()
            opt.step()

            with self.subTest(optimizer=name):
                # Same array objects inside the model and inside the optimizer
                for (p_model, _), (p_opt, _), old_id in zip(
                    model.parameters(), opt.params, ids_before
                ):
                    self.assertIs(p_model, p_opt)
                    self.assertEqual(id(p_model), old_id)
                self.assertFalse(np.allclose(model.layers[0].W, w_before["layer0.W"]))


class TestReset(unittest.TestCase):
    def _train_few_steps(self, model, w0, name, seed):
        model.set_weights(w0)
        opt = get_optimizer(name, model.parameters(), lr=0.01)
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(32, 60))
        y = rng.integers(0, 20, size=32)
        losses = []
        for _ in range(5):
            model.zero_grad()
            losses.append(model.compute_loss(model.forward(X), y))
            model.backward()
            opt.step()
        return losses, model.get_weights()

    def test_same_start_fresh_optimizer_same_seed_is_identical(self):
        model = MLP(seed=7)
        w0 = model.get_weights()
        for name in OPTIMIZERS:
            loss_a, w_a = self._train_few_steps(model, w0, name, seed=42)
            loss_b, w_b = self._train_few_steps(model, w0, name, seed=42)
            with self.subTest(optimizer=name):
                self.assertEqual(loss_a, loss_b)
                for key in w_a:
                    np.testing.assert_array_equal(w_a[key], w_b[key])
        # w0 itself must not have been mutated by training
        np.testing.assert_array_equal(w0["layer0.W"], MLP(seed=7).get_weights()["layer0.W"])


class TestAdamBiasCorrection(unittest.TestCase):
    def test_first_step_is_lr_times_sign_of_gradient(self):
        """At t=1, m_hat = g and v_hat = g^2, so each weight moves by ~lr * sign(g)."""
        param = np.array([0.0, 0.0, 0.0])
        grad = np.array([1e-4, -3.0, 250.0])
        opt = Adam([(param, grad)], lr=0.01)
        opt.step()

        self.assertEqual(opt.t, 1)
        np.testing.assert_allclose(opt.m[0], 0.1 * grad)
        np.testing.assert_allclose(opt.v[0], 0.001 * grad ** 2)
        expected = -0.01 * grad / (np.abs(grad) + 1e-8)
        np.testing.assert_allclose(param, expected, rtol=1e-12)
        # Without bias correction the first step would be ~lr * 0.1/sqrt(0.001) = 3.16 * lr
        self.assertAlmostEqual(abs(param[2]), 0.01, places=8)


if __name__ == "__main__":
    unittest.main()
