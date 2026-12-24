"""test_torch_python_backend - torch tensors without compiled torch: the package's backend in Python

Where the package has no compiled torch (the wheels), it registers a backend written in Python on the
torch of the environment as "torch" (cora/_torch_backend.py). Every operation of ops.def agrees with
lean as the table says, a reach agrees with eigen and returns torch tensors, and gradients through a
reach and through a network agree with the ones that the compiled backend gives: the same recorded
numbers are checked on both builds (the compiled one here when cora.has_torch). Registering keeps
torch's tensors for the compiled backend where it is built in, and the name "torch" for torch's.
"""

# Authors:       Claude Opus 5.5
# Written:       14-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp only: the Python package has no CORA counterpart.

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest


try:
    import torch
except ImportError:  # numpy only: nothing to test
    raise unittest.SkipTest("needs torch") from None

import cora
import numpy as np
import test_python_backend


# the backend under test: the compiled one where it is built in, else the package's in Python
PYTHON_TORCH = not cora.has_torch and "torch" in cora.choices(cora.backend).names()


@unittest.skipUnless(PYTHON_TORCH, "the package has compiled torch, or array-api-compat is missing")
class Equivalence(test_python_backend.Equivalence):
    BACKEND = "torch"
    ARRAYS = torch.Tensor


@unittest.skipUnless(PYTHON_TORCH, "the package has compiled torch, or array-api-compat is missing")
class PythonTorch(unittest.TestCase):
    # torch is listed, with torch's id, and torch tensors come back
    def test_torch_is_registered_with_its_id(self):
        self.assertIn("torch", cora.choices(cora.backend).names())
        with cora.backend("torch"):
            self.assertEqual(cora.current_backend(), "torch")
            self.assertIsInstance(cora.Tensor.eye(2), torch.Tensor)

    # a reach agrees with eigen, as torch tensors
    def test_a_reach_agrees_with_eigen(self):
        with cora.backend("eigen"):
            expected = [np.asarray(s.center) for s in _reach(np.asarray).time_interval]
        R = _reach(torch.tensor)
        for s, e in zip(R.time_interval, expected, strict=True):
            self.assertIsInstance(s.center, torch.Tensor)
            np.testing.assert_allclose(s.center.numpy(), e, rtol=1e-12, atol=1e-14)

    # float32 tensors stay float32
    def test_float32_stays_float32(self):
        Z = cora.sets.Zonotope(torch.ones(2, dtype=torch.float32), torch.eye(2, dtype=torch.float32))
        self.assertEqual((Z + Z).center.dtype, torch.float32)

    # the torch name is torch's, and it is filled once
    def test_the_name_torch_is_torch_s_and_taken_once(self):
        class Other(test_python_backend.array_backend_numpy.NumpyBackend):
            """Not torch."""

        with self.assertRaises(cora.errors.WrongValue):
            cora.register_backend("torch")(Other)
        with self.assertRaises(cora.errors.WrongValue):
            cora.register_backend("torch", replace=True)(cora._torch_backend.TorchBackend)


@unittest.skipUnless(cora.has_torch, "needs compiled torch")
class Compiled(unittest.TestCase):
    # the compiled backend keeps torch's tensors
    def test_no_backend_in_python_takes_torch_tensors(self):
        class Tensors(cora.ArrayApiBackend):
            xp = np
            array_type = torch.Tensor

        with self.assertRaises(cora.errors.WrongValue) as raised:
            cora.register_backend("torch_in_python")(Tensors)
        self.assertIn("torch", str(raised.exception))


@unittest.skipUnless(cora.has_torch or PYTHON_TORCH, "needs a torch backend")
class Gradients(unittest.TestCase):
    # the gradient of a loss of the reach against A, as the compiled backend gives it
    def test_reach_gradient_agrees_with_the_compiled_backend(self):
        A = torch.tensor(_A, dtype=torch.float64, requires_grad=True)
        with cora.backend("torch"):
            R = _reach(torch.tensor, A)
            loss = sum(R.time_point[k].interval().sup.sum() for k in range(1, len(R.time_point)))
        loss.backward()
        np.testing.assert_allclose(loss.item(), REACH_LOSS, rtol=1e-12)
        np.testing.assert_allclose(A.grad.numpy(), REACH_GRADIENT, rtol=1e-12, atol=1e-14)

    # no gradient is lost on the way through the backend, also with substeps (||A|| dt = 40)
    def test_reach_gradient_with_an_input_against_central_differences(self):
        for shift in (0.0, 400.0):
            at = [torch.tensor(x, dtype=torch.float64) for x in (
                np.array(_A) - shift * np.eye(2), [[1.0, 0.3], [0.5, 1.0]], [1.0, 0.5],
                [[0.1, 0.02], [0.03, 0.2]], [0.3, -0.2], [[0.1, 0.05]])]
            parts = [x.clone().requires_grad_() for x in at]
            _input_loss(parts).backward()
            for which, x in enumerate(at):
                numeric = torch.zeros_like(x)
                for e in range(x.numel()):
                    step = torch.zeros_like(x)
                    step.view(-1)[e] = 1e-6
                    up, down = (at[:which] + [x + s * step] + at[which + 1:] for s in (1, -1))
                    numeric.view(-1)[e] = (_input_loss(up) - _input_loss(down)).item() / 2e-6
                self.assertGreater(parts[which].grad.abs().sum().item(), 0)
                np.testing.assert_allclose(parts[which].grad.numpy(), numeric.numpy(), rtol=1e-5,
                                           atol=1e-6, err_msg=f"part {which}, shift {shift}")

    # the gradient through a network evaluated on a zonotope, against the input center
    def test_network_gradient_agrees_with_the_compiled_backend(self):
        rng = np.random.default_rng(3)
        layers = [(rng.normal(size=(6, 2)), rng.normal(size=6)), cora.nn.Tanh(),
                  (rng.normal(size=(2, 6)), rng.normal(size=2))]
        net = cora.nn.NeuralNetwork([(torch.tensor(layer[0]), torch.tensor(layer[1]))
                                     if isinstance(layer, tuple) else layer for layer in layers])
        c = torch.tensor([0.1, -0.2], dtype=torch.float64, requires_grad=True)
        with cora.backend("torch"):
            Y = net.evaluate(cora.sets.Zonotope(c, 0.1 * torch.eye(2, dtype=torch.float64)))
            loss = Y.interval().sup.sum()
        loss.backward()
        np.testing.assert_allclose(loss.item(), NETWORK_LOSS, rtol=1e-12)
        np.testing.assert_allclose(c.grad.numpy(), NETWORK_GRADIENT, rtol=1e-12, atol=1e-14)


# The numbers of the compiled backend (libtorch 2.15, CPU), recorded once.
REACH_LOSS = -0.3180292194019543
REACH_GRADIENT = [[2.5525975952828563, -3.02849643152212], [15.926215771949618, -10.345121745144642]]
NETWORK_LOSS = -2.7681901443496355
NETWORK_GRADIENT = [-0.7009660362561502, -2.1553148140416094]


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

_A = [[-0.1, 1.0], [-1.0, -0.1]]


def _input_loss(parts):
    """The sum of the upper bounds of the sets of x' = A x + B u, proven; parts: A, B, c, G, u, M."""
    A, B, c, G, u, M = parts
    with cora.backend("torch"):
        R = cora.dynamics.LinearSys(A, B).reach(
            cora.sets.Zonotope(c, G), input_set=cora.sets.Zonotope(u, M), time_step=0.1, t_final=0.3)
        assert R.proven
        return sum(Z.interval().sup.sum() for Z in R.time_interval)


def _reach(array, A=None):
    """The reach of the example: x' = A x from a box around (1, 0), 2 s in steps of 0.1."""

    def as64(x):
        return array(np.asarray(x, dtype=np.float64))

    system = cora.dynamics.LinearSys(as64(_A) if A is None else A)
    X0 = cora.sets.Zonotope(as64([1.0, 0.0]), as64(0.1 * np.eye(2)))
    return system.reach(X0, time_step=0.1, t_final=2.0, taylor_terms=6)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
