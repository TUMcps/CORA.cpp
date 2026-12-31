"""test_neur_net_contr_sys - NeurNetContrSys and the activations of NeuralNetwork in Python.
"""

# Authors:       Claude Sonnet 5.5
# Written:       11-November-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Niklas Kochdumper, Tobias Ladner
# CORA: contDynamics/@neurNetContrSys/neurNetContrSys.m
# CORA: contDynamics/@neurNetContrSys/reach.m
# CORA: contDynamics/@neurNetContrSys/simulate.m
# CORA: contDynamics/@neurNetContrSys/verify.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.nn import Linear, NeuralNetwork, Tanh


try:
    import torch
except ImportError:  # numpy-only build
    torch = None


class Activations(unittest.TestCase):
    def test_points_follow_the_activations(self):
        # one neuron with the weight 1
        nn = cora.nn.NeuralNetwork([(np.array([[1.0]]), np.array([0.0])), cora.nn.Sigmoid()])
        self.assertAlmostEqual(float(nn.evaluate(np.array([0.5]))[0]), 1 / (1 + np.exp(-0.5)), places=12)
        # and the same for tanh
        nn = cora.nn.NeuralNetwork([(np.array([[1.0]]), np.array([0.0])), cora.nn.Tanh()])
        self.assertAlmostEqual(float(nn.evaluate(np.array([0.5]))[0]), np.tanh(0.5), places=12)

    def test_an_unknown_layer_is_refused(self):
        with self.assertRaises(cora.errors.WrongValue):
            cora.nn.NeuralNetwork([(np.array([[1.0]]), np.array([0.0])), "swish"])

    def test_the_pairs_of_a_set_have_the_dimension_of_input_and_output(self):
        # two inputs and one output
        pairs = network().evaluate_with_input(start())
        self.assertEqual(pairs.dim, 3)


class ClosedLoop(unittest.TestCase):
    def test_the_sets_hold_a_run(self):
        sys = cora.dynamics.NeurNetContrSys(plant(), network(), 0.05)
        R = sys.reach(start(), 0.5, time_step=0.025, input_set=disturbance(), zonotope_order=20)
        self.assertTrue(R.completed)
        run = sys.simulate(np.array([[1.4, 2.3]]), 0.5, 0.025, u=np.array([0.005]))
        times, x = run.t, np.asarray(run.points())
        # the run lies in the interval enclosure of the set at every sample
        for k in range(1, len(times)):
            box = R.time_point[k].interval()
            lo, hi = np.asarray(box.inf), np.asarray(box.sup)
            self.assertTrue(np.all(x[k, 0] >= lo - 1e-9) and np.all(x[k, 0] <= hi + 1e-9))

    def test_the_system_is_a_dynamics_with_the_sizes_of_the_base(self):
        sys = cora.dynamics.NeurNetContrSys(plant(), network(), 0.05)
        self.assertIsInstance(sys, cora.dynamics.Dynamics)
        self.assertNotIsInstance(sys, cora.dynamics.ContDynamics)
        self.assertEqual((sys.name, sys.dim, sys.output_dim), ("NeurNetContrSys", 2, 2))
        self.assertEqual(sys.input_dim, 1)

    def test_the_polynomial_zonotope_start_completes(self):
        sys = cora.dynamics.NeurNetContrSys(plant(), network(), 0.05)
        R = sys.reach(cora.sets.PolyZonotope(start()), 0.5, time_step=0.025, input_set=disturbance())
        self.assertIsInstance(R, cora.dynamics.ReachSetPolyZonotope)
        self.assertTrue(R.completed and len(R.time_interval) == 20)

    def test_verify_decides(self):
        sys = cora.dynamics.NeurNetContrSys(plant(), network(), 0.05)
        rng = cora.Rng(1)
        # a loose half-space is verified, one that the start violates is falsified by a run
        loose = cora.specification.Specification.safe_set(
            cora.sets.Polytope(np.array([[1.0, 0.0]]), np.array([10.0]))
        )
        verdict = sys.verify(start(), 0.5, 10, rng, time_step=0.025, input_set=disturbance(), spec=loose)
        self.assertEqual(verdict, "VERIFIED")
        never = cora.specification.Specification.safe_set(
            cora.sets.Polytope(np.array([[1.0, 0.0]]), np.array([1.0]))
        )
        verdict = sys.verify(start(), 0.5, 10, rng, time_step=0.025, input_set=disturbance(), spec=never)
        self.assertEqual(verdict, "FALSIFIED")

    def test_verify_without_an_rng_is_seeded(self):
        sys = cora.dynamics.NeurNetContrSys(plant(), network(), 0.05)
        loose = cora.specification.Specification.safe_set(
            cora.sets.Polytope(np.array([[1.0, 0.0]]), np.array([10.0]))
        )
        options = {"time_step": 0.025, "input_set": disturbance(), "spec": loose}
        # a call without an rng equals one with Rng(0) (kSeed), and is the same at each call
        first = sys.verify(start(), 0.5, 10, **options)
        self.assertEqual(first, sys.verify(start(), 0.5, 10, **options))
        self.assertEqual(first, sys.verify(start(), 0.5, 10, cora.Rng(0), **options))
        self.assertEqual(first, "VERIFIED")

    def test_verify_with_splitting_and_the_regression_line(self):
        sys = cora.dynamics.NeurNetContrSys(plant(), network(), 0.05)
        loose = cora.specification.Specification.safe_set(
            cora.sets.Polytope(np.array([[1.0, 0.0]]), np.array([10.0]))
        )
        options = {"time_step": 0.025, "input_set": disturbance(), "spec": loose}
        verdict = sys.verify(start(), 0.5, 10, cora.Rng(1), split_depth=3, split_threads=2,
                             poly_method="regression", **options)
        self.assertEqual(verdict, "VERIFIED")
        # an own rule of the split: asked where the whole set cannot be proved
        seen = []

        def first(sys, box, initial):
            seen.append(box.dim)
            return 0

        cora.register(cora.dynamics.NeurNetContrSys.verify, "py_first", argument="split")(first)
        for bound in np.arange(2.36, 2.2, -0.01):
            options["spec"] = cora.specification.Specification.safe_set(
                cora.sets.Polytope(np.array([[0.0, 1.0]]), np.array([bound]))
            )
            verdict = sys.verify(start(), 0.5, 10, cora.Rng(5), split_depth=2, split_rule=first,
                                 **options)
            self.assertIn(verdict, ["VERIFIED", "UNKNOWN", "FALSIFIED"])
            if seen:
                break
        self.assertTrue(seen)
        for rule in ["py_first", "widest"]:
            sys.verify(start(), 0.5, 10, cora.Rng(5), split_depth=2, split_rule=rule, **options)
        with self.assertRaisesRegex(ValueError, "dimension"):
            sys.verify(start(), 0.5, 10, cora.Rng(5), split_depth=2, split_rule=lambda s: 7,
                       **options)
        # an unknown method is refused
        with self.assertRaises(ValueError):
            sys.verify(start(), 0.5, 10, cora.Rng(1), poly_method="no-such-method", **options)

    def test_wrong_inputs_are_refused(self):
        sys = cora.dynamics.NeurNetContrSys(plant(), network(), 0.05)
        with self.assertRaises(cora.errors.WrongValue):
            sys.reach(start(), 0.5, time_step=0.025)  # the external input set is missing


@unittest.skipUnless(torch is not None and cora.has_torch, "needs a build with torch")
class Linearization(unittest.TestCase):
    """The options of the plant's linearization reach the closed loop from Python."""

    def setUp(self):
        self.enterContext(cora.backend("torch"))  # torch is never the default
        self.nav = cora.dynamics.NonlinearSys(
            lambda x, u: [x[2] * cora.tensor.cos(x[3]), x[2] * cora.tensor.sin(x[3]), u[0], u[1]], 4, 2)
        generator = torch.Generator().manual_seed(0)
        sizes = [4, 16, 16, 2]
        self.weights = [(0.5 * torch.randn(o, i, generator=generator, dtype=torch.float64)
                         ).requires_grad_() for i, o in zip(sizes[:-1], sizes[1:], strict=True)]
        self.biases = [torch.zeros(o, dtype=torch.float64, requires_grad=True) for o in sizes[1:]]
        layers = [layer for W, b in zip(self.weights, self.biases, strict=True)
                  for layer in (Linear(W, b), Tanh())]
        self.sys = cora.dynamics.NeurNetContrSys(self.nav, NeuralNetwork(layers), 0.2)
        # the start set: the interval of the NAV example
        lo, hi = np.array([2.9, 2.9, 0.0, 0.0]), np.array([3.1, 3.1, 0.0, 0.0])
        self.X0 = cora.sets.Zonotope(cora.Tensor((lo + hi) / 2), cora.Tensor(np.diag((hi - lo) / 2)))
        self.options = dict(time_step=0.1, taylor_terms=1, zonotope_order=10, tensor_order=2,
                            error_order=0, intermediate_order=0)

    def test_the_default_steps_are_not_differentiable(self):
        with self.assertRaises(cora.errors.NotSupported):
            self.sys.reach(self.X0, 1.0, **self.options)

    def test_linear_step_and_error_bound_arrive(self):
        R = self.sys.reach(self.X0, 1.0, linear_step="cora", error_bound="loop", **self.options)
        self.assertTrue(R.completed)

    def test_a_gradient_reaches_the_weights(self):
        R = self.sys.reach(self.X0, 0.2, linear_step="cora", error_bound="loop", **self.options)
        box = R.time_point[-1].interval()
        (box.sup - box.inf).sum().backward()
        self.assertTrue(all(w.grad is not None and w.grad.abs().sum() > 0 for w in self.weights))

    def test_an_unknown_keyword_is_refused(self):
        with self.assertRaises(cora.errors.CORAError):
            self.sys.reach(self.X0, 1.0, linear_stepp="cora", **self.options)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def plant():
    """x' = (x2 + u_ext, (1 - x1^2) x2 - x1 + u_nn): the network drives the second input."""
    return cora.dynamics.NonlinearSys(lambda x, u: [x[1] + u[1], (1 - x[0] ** 2) * x[1] - x[0] + u[0]], 2, 2)


def network():
    return NeuralNetwork([
        Linear(np.array([[0.8, -0.5], [0.3, 0.9], [-0.6, 0.4]]), np.array([0.1, -0.2, 0.0])),
        Tanh(),
        Linear(np.array([[0.7, -0.4, 0.5]]), np.array([0.05])),
        Tanh(),
    ])


def start():
    return cora.sets.Zonotope(np.array([1.4, 2.3]), np.diag([0.05, 0.04]))


def disturbance():
    return cora.sets.Zonotope(np.array([0.0]), np.array([[0.01]]))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
