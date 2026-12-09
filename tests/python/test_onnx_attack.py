"""test_onnx_attack - falsification on the ONNX model for networks the C++ verifier refuses

A network that selects one of four fixed values by the integer cast of a free input (cctsdb_yolo's
patch position) is a set of four cells: its points truncate to the cells, the cell of a violating
value is sat and its counterexample the scoring's CORRECT, and with no violating value the cells'
enclosures prove unsat; a free input read otherwise is no set of cells. A quantized network
(smart_turn's QuantizeLinear chain), whose gradient is 0 almost everywhere, is falsified by the
signed steps of its float surrogate. Through cora.nn.verify both are instances without a C++
network, sat or unsat; a property the attack cannot read leaves them unknown at once.
"""

# Authors:       Claude Opus 5.5
# Written:       29-November-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import os
import tempfile
import time
import unittest


try:
    import numpy as np
    import onnx
    import onnxruntime  # noqa: F401
    import torch
    from onnx import TensorProto, helper, numpy_helper
except ImportError:  # the VNN-COMP front end needs onnx, onnxruntime and torch
    raise unittest.SkipTest("needs onnx, onnxruntime and torch") from None

import cora


if not cora.has_torch:
    raise unittest.SkipTest("needs a build with torch") from None

import cora.nn.counterexample as counterexample
import cora.nn.verify as nn_verify
from cora.nn.onnx_attack import IntegerCells, OnnxAttack
from cora.nn.onnx_intervals import OnnxIntervals
from cora.nn.onnx_network import OnnxNetwork
from cora.nn.vnnlib import parse_vnnlib


class Cells(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.onnx = os.path.join(self.dir.name, "cells.onnx")
        onnx.save(cell_net(), self.onnx)

    def test_cells_of_a_cast_input(self):
        prop = cell_property(self.dir.name, 0.5)[1]
        net = OnnxNetwork.load(self.onnx)
        cells = IntegerCells.of(net, prop.cases[0])
        self.assertEqual(cells.count, 4)
        self.assertEqual(cells.free.tolist(), [4])
        points = cells.points()
        np.testing.assert_array_equal(np.trunc(points[:, 4]), [0, 1, 2, 3])
        self.assertTrue(np.all(points[:, 4] >= 0.2) and np.all(points[:, 4] <= 3.7))
        np.testing.assert_array_equal(points[:, :4], np.tile([1.0, 2.0, 3.0, 4.0], (4, 1)))
        # each cell's intervals: the reals and the float32 interval, the cast input inside its cell
        for cell, value in zip(cells.cells(), range(4), strict=True):
            for lo, hi in cells.boxes(cell):
                self.assertEqual((np.trunc(lo[4]), np.trunc(hi[4])), (value, value))
        # an input read by an Add as well: no set of cells
        other = OnnxNetwork(cell_net(read_directly=True))
        self.assertIsNone(IntegerCells.of(other, prop.cases[0]))

    def test_sat_and_unsat(self):
        # Y <= 1.5: the first value (1) violates; Y <= 0.5: no value does, unsat by the cells
        path, prop = cell_property(self.dir.name, 1.5)
        attack = OnnxAttack(self.onnx, prop, OnnxNetwork.load(self.onnx))
        x, y, _ = attack.run(time.monotonic() + 30, lambda p: attack.outputs(p[None])[0])
        self.assertEqual(np.trunc(x[4]), 0.0)
        result = nn_verify.verify(nn_verify.load(self.onnx, path), 30)
        self.assertEqual(result.status, "sat")
        check, why = counterexample.check_counterexample(self.onnx, path, result.counterexample)
        self.assertEqual(check, counterexample.CORRECT, why)
        path, prop = cell_property(self.dir.name, 0.5)
        instance = nn_verify.load(self.onnx, path)
        self.assertIsNone(instance.network)
        result = nn_verify.verify(instance, 30)
        self.assertEqual(result.status, "unsat")
        self.assertEqual(result.stats["cells"], 4)
        # the enclosure of each cell holds its value
        cells = IntegerCells.of(OnnxNetwork.load(self.onnx), prop.cases[0])
        bounds = OnnxIntervals.load(self.onnx)
        for cell, value in zip(cells.cells(), (1.0, 2.0, 3.0, 4.0), strict=True):
            for lo, hi in cells.boxes(cell):
                y_lo, y_hi = bounds(lo, hi)
                self.assertTrue(y_lo[0] <= value <= y_hi[0])


class Quantized(unittest.TestCase):
    def test_surrogate_steps(self):
        # a quantized network: sat by the surrogate's gradient, CORRECT by the scoring's check
        with tempfile.TemporaryDirectory() as folder:
            onnx_path = os.path.join(folder, "q.onnx")
            onnx.save(quantized_net(), onnx_path)
            net = OnnxNetwork.load(onnx_path)
            corner = np.full(4, 3.0, dtype=np.float32) * np.sign(np.asarray(WQ, float) @ [1.0])
            with torch.no_grad():
                low = float(net(torch.from_numpy(-corner)[None])[0, 0])
            # the unsafe set: half a step above the output at the corner of the first step
            path = os.path.join(folder, "q.vnnlib")
            with open(path, "w") as out:
                out.write("".join(f"(declare-const X_{i} Real)\n" for i in range(4))
                          + "(declare-const Y_0 Real)\n"
                          + "".join(f"(assert (<= X_{i} 3.0))\n(assert (>= X_{i} -3.0))\n"
                                    for i in range(4))
                          + f"(assert (<= Y_0 {low + 0.05!r}))\n")
            # no C++ network (the quantization): the attack on the model
            instance = nn_verify.load(onnx_path, path)
            self.assertIsNone(instance.network)
            self.assertIn("QuantizeLinear", instance.why)
            result = nn_verify.verify(instance, 30)
            self.assertEqual(result.status, "sat")
            self.assertGreater(result.stats["onnx_attack_gradients"], 0)
            check, why = counterexample.check_counterexample(onnx_path, path,
                                                             result.counterexample)
            self.assertEqual(check, counterexample.CORRECT, why)
            # a property that cannot be read: unknown at once, as before
            instance = nn_verify.load(onnx_path, os.path.join(folder, "missing.vnnlib"))
            self.assertIsNone(instance.prop)
            self.assertEqual(nn_verify.verify(instance, 30).status, "unknown")


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

WQ = np.array([[0.5], [-1.0], [0.25], [0.75]], np.float32)


def cell_net(read_directly=False):
    """y = values[int(x[4])] * x[5] of x (6,), values = x[0:4] (a patch position as a cast
    input); read_directly: the position added to y as well."""
    init = {"s0": np.array([0], np.int64), "s4": np.array([4], np.int64),
            "four": np.array(4, np.int64), "five": np.array(5, np.int64),
            "axes": np.array([0], np.int64)}
    nodes = [helper.make_node("Slice", ["x", "s0", "s4", "axes"], ["values"]),
             helper.make_node("Gather", ["x", "four"], ["p"], axis=0),
             helper.make_node("Cast", ["p"], ["k"], to=TensorProto.INT64),
             helper.make_node("Unsqueeze", ["k", "axes"], ["kk"]),
             helper.make_node("Gather", ["values", "kk"], ["v"], axis=0),
             helper.make_node("Gather", ["x", "five"], ["w"], axis=0),
             helper.make_node("Mul", ["v", "w"], ["y" if not read_directly else "u"])]
    # the position read as a float as well: no cell
    if read_directly:
        nodes.append(helper.make_node("Add", ["u", "p"], ["y"]))
    graph = helper.make_graph(
        nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [6])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        [numpy_helper.from_array(a, n) for n, a in init.items()])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m


def cell_property(folder, rhs):
    """(path, Property) of x[0:4] = 1, 2, 3, 4, x[4] in [0.2, 3.7], x[5] = 1 and Y_0 <= rhs."""
    bounds = [(1.0, 1.0), (2.0, 2.0), (3.0, 3.0), (4.0, 4.0), (0.2, 3.7), (1.0, 1.0)]
    text = "".join(f"(declare-const X_{i} Real)\n" for i in range(6)) + "(declare-const Y_0 Real)\n"
    text += "".join(f"(assert (>= X_{i} {a!r}))\n(assert (<= X_{i} {b!r}))\n"
                    for i, (a, b) in enumerate(bounds))
    text += f"(assert (<= Y_0 {rhs!r}))\n"
    path = os.path.join(folder, f"cells_{rhs}.vnnlib")
    with open(path, "w") as out:
        out.write(text)
    return path, parse_vnnlib(text, 6, 1)


def quantized_net():
    """y = DQ(Q(DQ(Q(x)) W)) of x (1, 4): uint8 quantizations of the input and of the output."""
    # the quantized input, a product, the quantized output
    nodes = [helper.make_node("QuantizeLinear", ["x", "s", "z"], ["q"]),
             helper.make_node("DequantizeLinear", ["q", "s", "z"], ["d"]),
             helper.make_node("MatMul", ["d", "W"], ["h"]),
             helper.make_node("QuantizeLinear", ["h", "s2", "z2"], ["q2"]),
             helper.make_node("DequantizeLinear", ["q2", "s2", "z2"], ["y"])]
    init = {"s": np.array(0.05, np.float32), "z": np.array(128, np.uint8), "W": WQ,
            "s2": np.array(0.1, np.float32), "z2": np.array(100, np.uint8)}
    graph = helper.make_graph(
        nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1])],
        [numpy_helper.from_array(a, n) for n, a in init.items()])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m

# ----------------------------------------  END OF CODE  ----------------------------------------- #
