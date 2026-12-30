"""test_nn_verify - an ONNX instance through the C++ verifier: falsified, verified, unknown

A ReLU network of 2 inputs with a sat property (PGD finds a counterexample that passes the
scoring's check through the callback), an unsat one (CORA's verify and the zonotope bounding)
and a zero budget (unknown), on the eigen and the torch backend. A network that does not lower to
dense layers (a max pool) is unknown with the reason, one that C++ cannot take (a sine) with an
unreadable property at once; inputs masked by the property fold (nn4sys' mscn) and falsify;
masks fixed to other values in other cases fold group by group (unsat only if every group is; a
group left open gets a second round).
Two networks of a 2.0 query (equal-to with an inequality of inputs, isomorphic-to with equal
inputs) are one joint network: sat with a counterexample per network that the scoring's check
accepts, and unsat; a graph of two inputs is sat with a counterexample of both inputs that the
scoring's check accepts, and unsat; a product of an output and an input by the branch and bound
of intervals (sat and unsat). Robust witnesses: kept, repaired and written, or unknown (no margin).
"""

# Authors:       Claude Opus 5.5
# Written:       21-November-2026
# Last update:   29-November-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import os
import tempfile
import time
import unittest
from unittest import mock


try:
    import numpy as np
    import onnx
    import onnxruntime  # noqa: F401
    import torch  # noqa: F401  the torch backend of the second run
    from onnx import TensorProto, helper, numpy_helper
except ImportError:
    raise unittest.SkipTest("needs onnx, onnxruntime and torch") from None

import cora


if not cora.has_torch:
    raise unittest.SkipTest("needs a build with torch") from None

import cora.nn.counterexample as counterexample
import cora.nn.verify as nn_verify


class Verdicts(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.onnx = os.path.join(self.dir.name, "net.onnx")
        network(self.onnx)
        # the extremes of Y_0 - Y_1 over a fine grid decide the two properties
        g = np.linspace(-1, 1, 401)
        x = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
        d = outputs(x) @ np.array([1.0, -1.0])
        self.low = d.min()

    def property(self, name, rhs):
        """X in [-1, 1]^2 and the unsafe set Y_0 - Y_1 <= rhs (a 2.0 text)."""
        text = (
            "(vnnlib-version <2.0>)\n(declare-network N\n (declare-input X float32 [1, 2])\n"
            " (declare-output Y float32 [1, 2])\n)\n"
            + "".join(f"(assert (<= X[0,{i}] 1.0))\n(assert (>= X[0,{i}] -1.0))\n" for i in range(2))
            + f"(assert (<= (+ (* 1.0 Y[0,0]) (* -1.0 Y[0,1])) {rhs!r}))\n"
        )
        path = os.path.join(self.dir.name, name)
        with open(path, "w") as out:
            out.write(text)
        return path

    def test_falsified(self):
        # PGD finds a point that the scoring's check accepts, on both backends
        path = self.property("sat.vnnlib", float(self.low) + 0.05)
        for backend in ("eigen", "torch"):
            result = nn_verify.verify(nn_verify.load(self.onnx, path, backend=backend), 30,
                                      cora.nn.vnncomp_options("test"))
            self.assertEqual(result.status, "sat", backend)
            check, why = counterexample.check_counterexample(self.onnx, path, result.counterexample)
            self.assertEqual(check, counterexample.CORRECT, why)

    def test_falsified_robust(self):
        # the attack's robust witness is written as it is: its point, onnxruntime's output
        path = self.property("robust.vnnlib", float(self.low) + 0.05)
        result = nn_verify.verify(nn_verify.load(self.onnx, path), 30, cora.nn.vnncomp_options("test"))
        self.assertEqual(result.status, "sat")
        self.assertGreaterEqual(result.stats["robust_checks"], 1)
        self.assertNotIn("repaired", result.stats)
        prop = nn_verify.load(self.onnx, path).prop
        self.assertEqual(result.counterexample,
                         counterexample.write_counterexample(result.x, result.y, prop))

    def test_marginal_witness(self):
        # y_0 - y_1 = 0.1 x_0 + 0.2 x_1 - 0.3 is least at (-1, -1); 2e-8 above: no margin, unknown
        weights = (np.eye(2), [2.0, 2.0], [[0.1, 0.2], [0.0, 0.0]], [-0.6, 0.0])
        onnx_path = os.path.join(self.dir.name, "corner.onnx")
        network(onnx_path, weights=weights)
        sess = counterexample._session_v1(onnx_path)

        def replayed(x):
            y = sess.run(None, {sess.get_inputs()[0].name: np.float32(x)[None]})[0][0]
            return float(np.float64(y[0]) - np.float64(y[1]))

        corner = np.float32([-1.0, -1.0])
        path = self.property("corner.vnnlib", replayed(corner) + 2e-8)
        instance = nn_verify.load(onnx_path, path)
        result = nn_verify.verify(instance, 3, cora.nn.vnncomp_options("test"))
        self.assertEqual(result.status, "unknown")
        self.assertGreaterEqual(result.stats.get("repairs", 0), 1, result.stats)
        # a witness on the face of a property 1e-5 above the least value: repaired, CORRECT
        face = np.float32([-1.0, -1.0 + 5e-5])
        path = self.property("face.vnnlib", replayed(face))
        instance = nn_verify.load(onnx_path, path)
        confirm = nn_verify._Confirm(instance)
        confirm.deadline, confirm.timeout = time.monotonic() + 100, 100.0
        self.assertIsNotNone(confirm(face.astype(np.float64)))
        self.assertEqual(confirm.stats["repaired"], 1)
        xr, yr = confirm.repaired[face.tobytes()]
        text = counterexample.write_counterexample(xr, yr, instance.prop)
        self.assertEqual(counterexample.check_counterexample(onnx_path, path, text)[0],
                         counterexample.CORRECT)

    def test_repaired_witness_written(self):
        # a witness called short (the first check, patched) is repaired, the repaired one written
        path = self.property("repaired.vnnlib", float(self.low) + 0.05)
        instance = nn_verify.load(self.onnx, path)
        check = counterexample.RobustWitness.check
        calls = []

        def first_short(rw, x):
            xw, y, verdict = check(rw, x)
            calls.append(xw)
            return xw, y, dict(verdict, robust=verdict["robust"] and len(calls) > 1)

        with mock.patch.object(counterexample.RobustWitness, "check", first_short):
            result = nn_verify.verify(instance, 30, cora.nn.vnncomp_options("test"))
        self.assertEqual(result.status, "sat")
        self.assertEqual(result.stats["repaired"], 1)
        self.assertFalse(np.array_equal(result.x, calls[0]))
        np.testing.assert_array_equal(result.x, calls[-1])
        self.assertEqual(result.counterexample,
                         counterexample.write_counterexample(result.x, result.y, instance.prop))
        check_result, why = counterexample.check_counterexample(self.onnx, path,
                                                                result.counterexample)
        self.assertEqual(check_result, counterexample.CORRECT, why)

    def test_verified(self):
        # both boundings and both orders verify a set below the minimum
        path = self.property("unsat.vnnlib", float(self.low) - 0.5)
        instance = nn_verify.load(self.onnx, path)
        for options in (cora.nn.vnncomp_options("test"),
                        cora.nn.NnVerifyOptions(falsification_order="bound-first")):
            result = nn_verify.verify(instance, 60, options)
            self.assertEqual(result.status, "unsat", options.bounding_method)
            self.assertGreater(result.stats["boxes"], 0)

    def test_backend_by_its_scope(self):
        # a name that load does not have is refused; in lean's scope the bounds round outward
        path = self.property("unsat.vnnlib", float(self.low) - 0.5)
        with self.assertRaisesRegex(ValueError, "cora.backend"):
            nn_verify.load(self.onnx, path, backend="lean")
        for name, outward in (("eigen", 0), ("lean", 1)):
            with self.subTest(backend=name), cora.backend(name):
                result = nn_verify.verify(nn_verify.load(self.onnx, path), 30)
                self.assertEqual(result.status, "unsat")
                self.assertEqual(result.stats["outward_rounding"], outward)

    def test_unknown(self):
        # no time: unknown; a graph that is no dense chain: unknown with the reason
        path = self.property("hard.vnnlib", float(self.low) - 0.5)
        self.assertEqual(nn_verify.verify(nn_verify.load(self.onnx, path), 0.0).status, "unknown")
        instance = nn_verify.load(self.onnx, path)
        instance.network, instance.why = None, "a max pool"
        result = nn_verify.verify(instance, 10)
        self.assertEqual(result.status, "unknown")
        self.assertIn("max pool", result.stats["bounding"])

    def test_fail_fast(self):
        # a layer that C++ cannot take and a property that does not read: unknown at once
        path = os.path.join(self.dir.name, "erf.onnx")
        network(path, activation="Erf")
        instance = nn_verify.load(path, os.path.join(self.dir.name, "missing.vnnlib"))
        self.assertIsNone(instance.network)
        self.assertIsNone(instance.prop)
        result = nn_verify.verify(instance, 10)
        self.assertEqual(result.status, "unknown")
        self.assertIn("Erf", result.stats["bounding"])

    def test_fixed_inputs_fold(self):
        # nn4sys' mscn: a mean masked by inputs that the property fixes (the file's docstring)
        path = os.path.join(self.dir.name, "mask.onnx")
        masked_mean_network(path)
        mask = (1.0, 1.0, 0.0)
        box = "".join(
            f"(assert (<= X[0,{i},{j}] 1.0))\n(assert (>= X[0,{i},{j}] -1.0))\n"
            for i in range(3) for j in range(2)
        ) + "".join(
            f"(assert (<= X[0,{i},2] {m}))\n(assert (>= X[0,{i},2] {m}))\n" for i, m in enumerate(mask)
        )
        head = ("(vnnlib-version <2.0>)\n(declare-network N\n (declare-input X float32 [1, 3, 3])\n"
                " (declare-output Y float32 [1, 1])\n)\n")
        prop = os.path.join(self.dir.name, "mask.vnnlib")
        with open(prop, "w") as out:
            out.write(head + box + "(assert (<= Y[0,0] 100.0))\n")
        # it lowers and equals the graph at points of the interval; folded in one group
        instance = nn_verify.load(path, prop)
        self.assertIsNotNone(instance.network, instance.why)
        self.assertTrue(instance.folded)
        self.assertIsNone(instance.parts)
        rng = np.random.default_rng(5)
        for _ in range(5):
            x = np.concatenate([rng.uniform(-1, 1, (3, 2)), np.array(mask)[:, None]], 1)
            want = masked_mean(x)
            got = np.asarray(instance.network.evaluate(x.reshape(1, -1))).ravel()
            np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
        # one group: a folded property only with fold_one_group (nn4sys' preset)
        real, seen = nn_verify._verify_cases, []

        def margins(prop, network, cases, timeout, opts, confirm):
            seen.append(opts.verified_margin)
            return real(prop, network, cases, timeout, opts, confirm)

        with mock.patch.object(nn_verify, "_verify_cases", margins):
            nn_verify.verify(instance, 5, cora.nn.vnncomp_options("test"))
            nn_verify.verify(instance, 5, cora.nn.vnncomp_options("nn4sys"))
        rounding = nn_verify._group_rounding(instance.prop, None, instance.lowered[None])
        self.assertEqual(seen, [1e-4, 1e-6 + nn_verify.ROUNDING_CHAINS * rounding])
        # the rounding bound: below the margin, above the float64 net's error to extended precision
        self.assertGreater(rounding, 0.0)
        self.assertLess(nn_verify.ROUNDING_CHAINS * rounding, 1e-9)
        for _ in range(20):
            x = np.concatenate([rng.uniform(-1, 1, (3, 2)), np.array(mask)[:, None]], 1)
            got = np.asarray(instance.network.evaluate(x.reshape(1, -1))).ravel()
            self.assertLessEqual(float(abs(got - masked_mean(x, np.longdouble)).max()),
                                 rounding)
        # the attack's counterexample passes the scoring's check
        result = nn_verify.verify(instance, 20, cora.nn.vnncomp_options("test"))
        self.assertEqual(result.status, "sat")
        check, why = counterexample.check_counterexample(path, prop, result.counterexample)
        self.assertEqual(check, counterexample.CORRECT, why)
        # a free mask: no constant to fold, unknown with the reason
        with open(prop, "w") as out:
            out.write(head + box.replace("(>= X[0,2,2] 0.0)", "(>= X[0,2,2] -1.0)")
                      + "(assert (<= Y[0,0] 100.0))\n")
        self.assertIsNone(nn_verify.load(path, prop).network)


    def test_fixed_inputs_fold_in_groups(self):
        # mscn's masks fixed to other values in other cases: one folded network per mask
        path = os.path.join(self.dir.name, "mask.onnx")
        masked_mean_network(path)
        masks = [(1.0, 1.0, 0.0), (1.0, 0.0, 1.0), (1.0, 1.0, 0.0)]

        def case(mask, k):
            # the features in [-1, 1] (one fixed to k / 4), the mask fixed
            bounds = [(-1.0, 1.0)] * 6
            bounds[0] = (k / 4, k / 4)
            bounds = [bounds[2 * i + j] if j < 2 else (m, m) for i, m in enumerate(mask)
                      for j in range(3)]
            return "(and " + " ".join(f"(>= X_{i} {lo}) (<= X_{i} {hi})"
                                       for i, (lo, hi) in enumerate(bounds)) + ")"

        def write(rhs):
            prop = os.path.join(self.dir.name, "groups.vnnlib")
            with open(prop, "w") as out:
                out.write("".join(f"(declare-const X_{i} Real)\n" for i in range(9))
                          + "(declare-const Y_0 Real)\n(assert (or "
                          + " ".join(case(m, k) for k, m in enumerate(masks)) + "))\n"
                          + f"(assert (>= Y_0 {rhs}))\n")
            return prop

        bound = float(np.abs(WO).ravel() @ np.abs(WF).sum(0)) + 1.0  # |y| < bound on the intervals
        prop = write(bound)
        instance = nn_verify.load(path, prop)
        self.assertIsNotNone(instance.network, instance.why)
        self.assertEqual([cases for _, cases in instance.parts], [[0, 2], [1]])
        rng = np.random.default_rng(6)
        for network, cases in instance.parts:
            for k in cases:
                for _ in range(3):
                    x = np.concatenate([rng.uniform(-1, 1, (3, 2)), np.array(masks[k])[:, None]], 1)
                    x[0, 0] = k / 4
                    got = np.asarray(network.evaluate(x.reshape(1, -1))).ravel()
                    np.testing.assert_allclose(got, masked_mean(x), rtol=1e-6, atol=1e-6)
        real, seen = nn_verify._verify_cases, []

        def first_open(prop, network, cases, timeout, opts, confirm):
            # the first part open in its first round: the second round decides it
            seen.append((cases, opts.verified_margin, opts.dtype, opts.bounding_method))
            if cases == [1] and len(seen) == 1:
                return {"status": "unknown", "stats": {}, "note": "", "fallbacks": []}
            return real(prop, network, cases, timeout, opts, confirm)

        # the default options: the margin 1e-5, CORA's bounding, no second round (unknown)
        options = cora.nn.vnncomp_options("test")
        with mock.patch.object(nn_verify, "_verify_cases", first_open):
            result = nn_verify.verify(instance, 30, options)
        self.assertEqual(result.status, "unknown")
        self.assertNotIn("parts_retried", result.stats)
        self.assertEqual([c for c, *_ in seen], [[1], [0, 2]])
        self.assertEqual(seen[0][1:], (1e-5, "float64", options.bounding_method))
        # nn4sys' preset: the margin 1e-6, the folded bounding, the second round decides it
        options, seen[:] = cora.nn.vnncomp_options("nn4sys"), []
        with mock.patch.object(nn_verify, "_verify_cases", first_open):
            result = nn_verify.verify(instance, 30, options)
        self.assertEqual(result.status, "unsat")
        self.assertEqual((result.stats["parts"], result.stats["parts_retried"]), (2, 1))
        self.assertEqual([c for c, *_ in seen], [[1], [0, 2], [1]])
        margin = 1e-6 + nn_verify.ROUNDING_CHAINS * nn_verify._group_rounding(
            instance.prop, [1], instance.lowered[(1,)])
        self.assertEqual(seen[0][1:], (margin, "float64", "zonotope-alpha"))
        # the parts' margin, float64 search and bounding were the call's own
        self.assertEqual((options.verified_margin, options.dtype), (1e-4, None))
        # and the result tells which options of the call they replaced
        own = result.fallbacks[0]
        self.assertEqual(own["why"], "a property with fixed inputs")
        self.assertIn("verified_margin=0.0001", own["replaced"])
        self.assertIn("verified_margin=1e-06", own["by"])
        # a search dtype that is set stays
        options, seen[:] = cora.nn.vnncomp_options("nn4sys", dtype="float32"), []
        with mock.patch.object(nn_verify, "_verify_cases", first_open):
            nn_verify.verify(instance, 30, options)
        self.assertEqual({dtype for _, _, dtype, _ in seen}, {"float32"})
        # a reachable output: sat, the counterexample checked on the graph
        prop = write(-bound)
        result = nn_verify.verify(nn_verify.load(path, prop), 30, cora.nn.vnncomp_options("test"))
        self.assertEqual(result.status, "sat")
        check, why = counterexample.check_counterexample(path, prop, result.counterexample)
        self.assertEqual(check, counterexample.CORRECT, why)
        # large groups (mscn_2048d_dual's) built one at a time when verified: the same verdicts
        lazy = nn_verify.LAZY_PARTS_BYTES
        nn_verify.LAZY_PARTS_BYTES = 0
        try:
            for rhs, want in ((bound, "unsat"), (-bound, "sat")):
                prop = write(rhs)
                instance = nn_verify.load(path, prop)
                self.assertIsInstance(instance.parts[1][0], nn_verify._LazyPart)
                result = nn_verify.verify(instance, 30, cora.nn.vnncomp_options("test"))
                self.assertEqual(result.status, want)
                if want == "sat":
                    check, why = counterexample.check_counterexample(path, prop,
                                                                     result.counterexample)
                    self.assertEqual(check, counterexample.CORRECT, why)
        finally:
            nn_verify.LAZY_PARTS_BYTES = lazy


class SeveralNetworks(unittest.TestCase):
    """VNN-LIB 2.0's pairs: monotonic_acasxu's equal-to (one file) with X_g[0] <= X_f[0] and
    X_g[1] == X_f[1], isomorphic_acasxu's isomorphic-to (two files) with X_g == X_f."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.f = os.path.join(self.dir.name, "f.onnx")
        self.g = os.path.join(self.dir.name, "g.onnx")
        network(self.f)
        network(self.g, weights=(W1 * 1.1, B1, W2, B2 + 0.05))

    def write(self, relation, unsafe, related="equal-to"):
        """X_f in [-1, 1]^2, the relations of X_g, the unsafe outputs; its path."""
        text = (
            "(vnnlib-version <2.0>)\n"
            "(declare-network f\n (declare-input X_f float32 [1, 2])\n"
            " (declare-output Y_f float32 [1, 2])\n)\n"
            f"(declare-network g\n ({related} f)\n (declare-input X_g float32 [1, 2])\n"
            " (declare-output Y_g float32 [1, 2])\n)\n"
            + "".join(f"(assert (and (<= X_f[0,{i}] 1.0) (>= X_f[0,{i}] -1.0)))\n" for i in range(2))
            + relation + unsafe
        )
        path = os.path.join(self.dir.name, "pair.vnnlib")
        with open(path, "w") as out:
            out.write(text)
        return path

    def test_monotonic(self):
        # min over X_g[0] <= X_f[0] (X_g[0] >= -1) of Y_g[0] - Y_f[0], X_g[1] = X_f[1], on a grid
        g = np.linspace(-1, 1, 81)
        a, c, b = np.meshgrid(g, g, g, indexing="ij")
        keep = b <= a
        xf = np.stack([a[keep], c[keep]], 1)
        xg = np.stack([b[keep], c[keep]], 1)
        low = (outputs(xg) - outputs(xf))[:, 0].min()
        relation = ("(assert (and (>= X_f[0,0] X_g[0,0]) (>= X_g[0,0] -1.0)))\n"
                    "(assert (== X_f[0,1] X_g[0,1]))\n")
        field = str([("f", self.f), ("g", self.f)])
        sat = self.write(relation, f"(assert (<= (- Y_g[0,0] Y_f[0,0]) {float(low) + 0.05!r}))\n")
        result = nn_verify.verify(nn_verify.load(field, sat), 30, cora.nn.vnncomp_options("test"))
        self.assertEqual(result.status, "sat")
        check, why = counterexample.check_counterexample(field, sat, result.counterexample)
        self.assertEqual(check, counterexample.CORRECT, why)
        x = np.asarray(result.x, dtype=np.float64)
        self.assertLessEqual(x[2], x[0])
        self.assertEqual(x[1], x[3])
        # the counterexample per network: X_f, Y_f, X_g, Y_g
        heads = [line.split()[0] for line in result.counterexample.splitlines() if "[" in line]
        self.assertEqual(heads, ["X_f", "Y_f", "X_g", "Y_g"])
        unsat = self.write(relation, f"(assert (<= (- Y_g[0,0] Y_f[0,0]) {float(low) - 0.5!r}))\n")
        result = nn_verify.verify(nn_verify.load(field, unsat), 30, cora.nn.vnncomp_options("test"))
        self.assertEqual(result.status, "unsat")

    def test_isomorphic(self):
        # X_g == X_f, two files: the largest Y_g[0] - Y_f[0] on a grid
        relation = "".join(f"(assert (== X_f[0,{i}] X_g[0,{i}]))\n" for i in range(2))
        g = np.linspace(-1, 1, 401)
        x = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
        gap = (outputs(x, (W1 * 1.1, B1, W2, B2 + 0.05)) - outputs(x))[:, 0]
        field = str([("f", self.f), ("g", self.g)])
        for rhs, want in ((float(gap.max()) - 0.05, "sat"), (float(gap.max()) + 0.5, "unsat")):
            path = self.write(relation, f"(assert (>= (- Y_g[0,0] Y_f[0,0]) {rhs!r}))\n",
                              "isomorphic-to")
            instance = nn_verify.load(field, path)
            self.assertEqual(instance.network.input_dim, 2)  # X_g read from X_f
            result = nn_verify.verify(instance, 30, cora.nn.vnncomp_options("test"))
            self.assertEqual(result.status, want)
            if want == "sat":
                check, why = counterexample.check_counterexample(field, path, result.counterexample)
                self.assertEqual(check, counterexample.CORRECT, why)
                # the same counterexample with X_g moved breaks X_g == X_f
                moved = result.counterexample.replace(f"X_g float32 [1, 2]\n{float(result.x[2])!r}",
                                                      "X_g float32 [1, 2]\n0.123", 1)
                self.assertNotEqual(moved, result.counterexample)
                check, _ = counterexample.check_counterexample(field, path, moved)
                self.assertEqual(check, counterexample.SPEC_NOT_VIOLATED)

    def test_several_inputs(self):
        # smart_turn's two inputs: sat with a counterexample of both, as the scoring's check, unsat
        path = os.path.join(self.dir.name, "two.onnx")
        two_input_network(path)
        # the least Y_0 - Y_1 over samples of the interval of both inputs
        rng = np.random.default_rng(1)
        ab = rng.uniform(-1, 1, (200000, 4))
        y = np.maximum(ab[:, :2] + ab[:, 2:], 0.0) @ WT
        low = float((y[:, 0] - y[:, 1]).min())
        head = ("(vnnlib-version <2.0>)\n(declare-network N\n (declare-input A float32 [1, 2])\n"
                " (declare-input B float32 [1, 2])\n (declare-output Y float32 [1, 2])\n)\n")
        box = "".join(f"(assert (<= {v}[0,{i}] 1.0))\n(assert (>= {v}[0,{i}] -1.0))\n"
                      for v in "AB" for i in range(2))
        for name, rhs, want in (("sat.vnnlib", low + 0.05, "sat"), ("unsat.vnnlib", low - 1.0,
                                                                     "unsat")):
            prop = os.path.join(self.dir.name, name)
            with open(prop, "w") as out:
                out.write(head + box + f"(assert (<= (- Y[0,0] Y[0,1]) {rhs!r}))\n")
            # each backend's verdict, the counterexample written for both inputs
            for backend in ("eigen", "torch"):
                instance = nn_verify.load(path, prop, backend=backend)
                self.assertIsNotNone(instance.network, instance.why)
                result = nn_verify.verify(instance, 30, cora.nn.vnncomp_options("test"))
                self.assertEqual(result.status, want, backend)
                if want == "sat":
                    self.assertIn("A float32 [1, 2]", result.counterexample)
                    self.assertIn("B float32 [1, 2]", result.counterexample)
                    check, why = counterexample.check_counterexample(path, prop,
                                                                     result.counterexample)
                    self.assertEqual(check, counterexample.CORRECT, why)


class Nonlinear(unittest.TestCase):
    def test_products_of_inputs_and_outputs(self):
        # Y_0 X_0 >= c: sat below the grid's largest value, unsat above it
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = os.path.join(tmp, "net.onnx")
            network(onnx_path)
            g = np.linspace(-1, 1, 401)
            x = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
            best = float((outputs(x)[:, 0] * x[:, 0]).max())
            # each property through the branch and bound of the intervals
            for rhs, want in ((best - 0.05, "sat"), (best + 0.5, "unsat")):
                path = os.path.join(tmp, "nl.vnnlib")
                with open(path, "w") as out:
                    out.write(
                        "(vnnlib-version <2.0>)\n(declare-network N\n"
                        " (declare-input X float32 [1, 2])\n (declare-output Y float32 [1, 2])\n)\n"
                        + "".join(f"(assert (<= X[0,{i}] 1.0))\n(assert (>= X[0,{i}] -1.0))\n"
                                  for i in range(2))
                        + f"(assert (>= (* Y[0,0] X[0,0]) {rhs!r}))\n")
                instance = nn_verify.load(onnx_path, path)
                self.assertIsNotNone(instance.nonlinear)
                result = nn_verify.verify(instance, 30)
                self.assertEqual(result.status, want)
                self.assertEqual(result.stats["bounding"], "nonlinear-bab")
                if want == "sat":
                    check, why = counterexample.check_counterexample(onnx_path, path,
                                                                     result.counterexample)
                    self.assertEqual(check, counterexample.CORRECT, why)


class Precision(unittest.TestCase):
    def test_tf32_off_at_first_torch_tensor(self):
        # a fresh process: the first torch tensor handed to cora turns TensorFloat-32 off
        import subprocess
        import sys

        code = (
            "import torch, cora\n"
            "torch.backends.cudnn.allow_tf32 = True\n"
            "torch.backends.cuda.matmul.allow_tf32 = True\n"
            "cora.sets.Zonotope(torch.zeros(2, dtype=torch.float64), torch.eye(2, dtype=torch.float64))\n"
            "print(torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)\n"
        )
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env=dict(os.environ), check=True).stdout.split()
        self.assertEqual(out[-2:], ["False", "False"])


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

RNG = np.random.default_rng(11)

W1, B1 = RNG.standard_normal((16, 2)).astype(np.float32), RNG.standard_normal(16).astype(np.float32)

W2, B2 = RNG.standard_normal((2, 16)).astype(np.float32), RNG.standard_normal(2).astype(np.float32)


def network(path, activation="Relu", weights=None):
    """y = W2 relu(W1 x + b1) + b2 for x of shape (1, 2) (or another activation, other weights)."""
    w1, b1, w2, b2 = (np.asarray(w, dtype=np.float32) for w in (weights or (W1, B1, W2, B2)))
    nodes = [
        helper.make_node("Gemm", ["x", "W1", "b1"], ["h"], transB=1),
        helper.make_node(activation, ["h"], ["r"]),
        helper.make_node("Gemm", ["r", "W2", "b2"], ["y"], transB=1),
    ]
    init = [numpy_helper.from_array(a, n) for n, a in (("W1", w1), ("b1", b1), ("W2", w2), ("b2", b2))]
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        init,
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, path)


WF = RNG.standard_normal((2, 4)).astype(np.float32)

WO = RNG.standard_normal((1, 4)).astype(np.float32)


def masked_mean_network(path):
    """mscn's set mean: X (1, 3, 3) split into features (1, 3, 2) and a mask (1, 3, 1);
    y = WO (sum_i mask_i relu(f_i WF)) / sum_i mask_i."""
    # the mean of the masked features, then one output
    nodes = [
        helper.make_node("Split", ["x"], ["f", "m"], axis=-1, split=[2, 1]),
        helper.make_node("MatMul", ["f", "WF"], ["h"]),
        helper.make_node("Relu", ["h"], ["r"]),
        helper.make_node("Mul", ["r", "m"], ["rm"]),
        helper.make_node("ReduceSum", ["rm"], ["s"], axes=[1], keepdims=0),
        helper.make_node("ReduceSum", ["m"], ["c"], axes=[1], keepdims=0),
        helper.make_node("Div", ["s", "c"], ["mean"]),
        helper.make_node("Gemm", ["mean", "WO"], ["y"], transB=1),
    ]
    # the graph of opset 11 (Split's sizes an attribute)
    init = [numpy_helper.from_array(WF, "WF"), numpy_helper.from_array(WO, "WO")]
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1])],
        init,
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    m.ir_version = 7
    onnx.save(m, path)


def masked_mean(x, dtype=np.float64):
    """masked_mean_network on one input (3, 3) in float64 (or dtype)."""
    x = np.asarray(x, dtype=dtype)
    f, m = x[:, :2], x[:, 2:]
    mean = (np.maximum(f @ WF.astype(dtype), 0) * m).sum(0) / m.sum()
    return WO.astype(dtype) @ mean


def outputs(x, weights=None):
    """The network on the rows x in float64 (of other weights)."""
    w1, b1, w2, b2 = (np.asarray(w, dtype=np.float32).astype(np.float64)
                      for w in (weights or (W1, B1, W2, B2)))
    return np.maximum(x @ w1.T + b1, 0) @ w2.T + b2


WT = np.array([[1.0, -1.0], [0.5, 2.0]], np.float32)


def two_input_network(path):
    """y = relu(a + b) WT of two inputs a, b of shape (1, 2)."""
    graph = helper.make_graph(
        [helper.make_node("Add", ["a", "b"], ["s"]), helper.make_node("Relu", ["s"], ["r"]),
         helper.make_node("MatMul", ["r", "WT"], ["y"])],
        "g",
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 2]) for n in ("a", "b")],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        [numpy_helper.from_array(WT, "WT")],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, path)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
