"""test_onnx_intervals - sound interval enclosures of ONNX graphs (cora.nn.onnx_intervals)

A dense network with Add, Sub, Mul, Div and Sqrt encloses its exact value (rational arithmetic of
the float64 point) at points; a convolutional network and one of YOLO's head operators (MaxPool,
Resize, Clip, Min, Max, Where, ScatterND, ArgMax, Equal, Cast) enclose the float64 network at
points sampled in a small interval, and onnxruntime's float32 outputs to float32 accuracy; an ArgMax
of overlapping entries, a Cast across an integer and a division by an interval that holds 0 are
Undecided; a network loaded in float32 is refused; excludes decides an interval against polytopes.
"""

# Authors:       Claude Opus 5.5
# Written:       29-November-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest
from fractions import Fraction


try:
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from onnx import TensorProto, helper, numpy_helper
except ImportError:  # the VNN-COMP front end needs onnx, onnxruntime and torch
    raise unittest.SkipTest("needs onnx, onnxruntime and torch") from None

import cora


if not cora.has_torch:
    raise unittest.SkipTest("needs a build with torch") from None

from cora.nn.onnx_intervals import OnnxIntervals, Undecided, excludes
from cora.nn.onnx_network import OnnxNetwork


class Enclosures(unittest.TestCase):
    def test_exact_value_at_points(self):
        # the rational value of the float64 point lies in the enclosure of the point interval
        m, init = dense_net()
        bounds = OnnxIntervals(OnnxNetwork(m, dtype=torch.float64))
        for _ in range(20):
            x = RNG.uniform(-2, 2, 3)
            lo, hi = bounds(x, x)
            exact = exact_dense(x, init)
            for j, value in enumerate(exact):
                self.assertLessEqual(Fraction(float(lo[j])), value)
                self.assertLessEqual(value, Fraction(float(hi[j])))
            self.assertLess(float(np.max(hi - lo)), 1e-12)

    def test_sampled_points_in_a_box(self):
        # every float64 output of points of an interval inside its enclosure; onnxruntime's near
        for m, n in ((conv_net(), 2 * 6 * 6), (head_net(), 8)):
            net = OnnxNetwork(m, dtype=torch.float64)
            bounds = OnnxIntervals(net)
            center = RNG.uniform(0.2, 0.8, n)
            lo, hi = center - 1e-4, center + 1e-4
            if n == 8:
                # the head's label: fixed to the class of the scores
                center[7] = lo[7] = hi[7] = float(np.argmax(center[4:7]))
            y_lo, y_hi = bounds(lo, hi)
            x = np.vstack([lo, hi, RNG.uniform(lo, hi, (30, n))])
            with torch.no_grad():
                y = np.stack([net._sample(torch.from_numpy(p).reshape(net.input_shape))
                              .reshape(-1).numpy() for p in x])
            self.assertTrue(np.all(y >= y_lo) and np.all(y <= y_hi))
            ort_y = onnxruntime_rows(m, center[None].astype(np.float32))[0]
            point = bounds(center, center)
            np.testing.assert_allclose(point[0], ort_y, rtol=1e-5, atol=1e-5)

    def test_undecided(self):
        net = OnnxNetwork(head_net(), dtype=torch.float64)
        bounds = OnnxIntervals(net)
        # an interval wide enough that the ArgMax's entries overlap
        with self.assertRaises(Undecided):
            bounds(np.zeros(8), np.ones(8))
        # a Cast to an integer of a value across an integer
        cast = OnnxIntervals(OnnxNetwork(cast_net(), dtype=torch.float64))
        self.assertEqual(float(cast(np.array([2.2]), np.array([2.9]))[0][0]), 2.0)
        with self.assertRaises(Undecided):
            cast(np.array([2.5]), np.array([3.5]))
        # a division by an interval that holds 0
        div = OnnxIntervals(OnnxNetwork(div_net(), dtype=torch.float64))
        self.assertGreater(float(div(np.array([1.0]), np.array([2.0]))[0][0]), 0.0)
        with self.assertRaises(Undecided):
            div(np.array([-1.0]), np.array([1.0]))
        # the constants of a float32 network may be roundings: refused
        with self.assertRaises(ValueError):
            OnnxIntervals(OnnxNetwork(cast_net(), dtype=torch.float32))

    def test_excludes(self):
        A, b = np.array([[1.0, 0.0]]), np.array([0.5])  # y_0 <= 0.5
        self.assertTrue(excludes(np.array([0.6, -1.0]), np.array([0.9, 1.0]), [(A, b)]))
        self.assertFalse(excludes(np.array([0.4, -1.0]), np.array([0.9, 1.0]), [(A, b)]))
        # a union: excluded only from both polytopes
        A2, b2 = np.array([[-1.0, 0.0]]), np.array([-0.95])  # y_0 >= 0.95
        self.assertTrue(excludes(np.array([0.6, 0.0]), np.array([0.9, 0.0]), [(A, b), (A2, b2)]))
        self.assertFalse(excludes(np.array([0.6, 0.0]), np.array([0.96, 0.0]), [(A, b), (A2, b2)]))
        # at the boundary itself: not excluded (A y <= b holds there)
        self.assertFalse(excludes(np.array([0.5, 0.0]), np.array([0.5, 0.0]), [(A, b)]))


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

RNG = np.random.default_rng(7)


def model(nodes, inputs, outputs, initializers, opset=13):
    """A model of the nodes with float32 inputs and outputs (name, shape), of the opset."""
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in inputs],
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in outputs],
        [numpy_helper.from_array(a, name) for name, a in initializers.items()],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m


def onnxruntime_rows(m, x):
    """onnxruntime's outputs of the rows x, one sample of the declared shape at a time."""
    sess = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
    return np.stack([sess.run(None, {inp.name: xi.reshape(shape)})[0].reshape(-1) for xi in x])


def dense_net():
    """y = sqrt((W2 relu(W1 x + b1) + b2) * c / d - e + 5) of x (1, 3): every arithmetic node,
    and its initializers."""
    init = {"W1": RNG.standard_normal((4, 3)).astype(np.float32),
            "b1": RNG.standard_normal(4).astype(np.float32),
            "W2": RNG.standard_normal((2, 4)).astype(np.float32),
            "b2": RNG.standard_normal(2).astype(np.float32),
            "c": np.array([0.3, -1.7], np.float32), "d": np.array([2.9, 0.7], np.float32),
            "e": np.array(0.1, np.float32), "five": np.array(5.0, np.float32)}
    nodes = [helper.make_node("Gemm", ["x", "W1", "b1"], ["h"], transB=1),
             helper.make_node("Relu", ["h"], ["r"]),
             helper.make_node("Gemm", ["r", "W2", "b2"], ["g"], transB=1),
             helper.make_node("Mul", ["g", "c"], ["p"]),
             helper.make_node("Div", ["p", "d"], ["q"]),
             helper.make_node("Sub", ["q", "e"], ["s"]),
             helper.make_node("Mul", ["s", "s"], ["s2"]),
             helper.make_node("Add", ["s2", "five"], ["t"]),
             helper.make_node("Sqrt", ["t"], ["y"])]
    return model(nodes, [("x", [1, 3])], [("y", [1, 2])], init), init


def exact_dense(x, init):
    """dense_net's outputs at x in rational arithmetic (each a SquareRoot of its rational)."""
    f = lambda a: [Fraction(float(v)) for v in np.asarray(a, dtype=np.float64).reshape(-1)]  # noqa: E731
    xs = f(x)
    W1 = np.asarray(init["W1"], dtype=np.float64)
    W2 = np.asarray(init["W2"], dtype=np.float64)
    h = [sum(Fraction(float(W1[i, j])) * xs[j] for j in range(3)) + f(init["b1"])[i]
         for i in range(4)]
    r = [max(v, Fraction(0)) for v in h]
    g = [sum(Fraction(float(W2[i, j])) * r[j] for j in range(4)) + f(init["b2"])[i]
         for i in range(2)]
    c, d, e = f(init["c"]), f(init["d"]), f(init["e"])[0]
    t = [(g[i] * c[i] / d[i] - e) ** 2 + 5 for i in range(2)]
    return [SquareRoot(v) for v in t]


class SquareRoot:
    """The square root of a positive rational, compared with rationals by squares."""

    def __init__(self, square):
        self.square = square

    def __le__(self, other):
        return self.square <= other * other

    def __ge__(self, other):
        return self.square >= other * other


def conv_net():
    """Conv (2 -> 3 channels, 3x3, pads 1) of x (1, 2, 6, 6), Relu, a 2x2 MaxPool, Gemm."""
    init = {"Wc": RNG.standard_normal((3, 2, 3, 3)).astype(np.float32),
            "bc": RNG.standard_normal(3).astype(np.float32),
            "Wd": RNG.standard_normal((2, 27)).astype(np.float32),
            "bd": RNG.standard_normal(2).astype(np.float32)}
    nodes = [helper.make_node("Conv", ["x", "Wc", "bc"], ["c"], pads=[1, 1, 1, 1]),
             helper.make_node("Relu", ["c"], ["r"]),
             helper.make_node("MaxPool", ["r"], ["p"], kernel_shape=[2, 2], strides=[2, 2]),
             helper.make_node("Flatten", ["p"], ["f"]),
             helper.make_node("Gemm", ["f", "Wd", "bd"], ["y"], transB=1)]
    return model(nodes, [("x", [1, 2, 6, 6])], [("y", [1, 2])], init)


def head_net():
    """A YOLO head on x (8,): a 2x2 map of x[0:4] resized by 2 (nearest), its max with the
    constant 0.3, Clip to [0, 0.9], a ScatterND of 0 into it, Min and Where; the class scores
    x[4:7] by ArgMax, Equal to x[7] (a label), Cast to float, times the map's sum."""
    init = {"shape": np.array([1, 1, 2, 2], np.int64), "scales": np.array([1, 1, 2, 2], np.float32),
            "floor": np.array(0.3, np.float32), "lo": np.array(0.0, np.float32),
            "hi": np.array(0.9, np.float32), "where": np.array([[0, 0, 1, 1]], np.int64),
            "zero": np.array([0.0], np.float32), "cap": np.array(0.7, np.float32),
            "mask": np.array([[True, False], [True, True]]), "s0": np.array([0], np.int64),
            "s4": np.array([4], np.int64), "s7": np.array([7], np.int64),
            "s8": np.array([8], np.int64), "axes": np.array([0], np.int64)}
    # the map: a resize, bounds, a scatter and a selection
    nodes = [helper.make_node("Slice", ["x", "s0", "s4", "axes"], ["v"]),
             helper.make_node("Reshape", ["v", "shape"], ["m"]),
             helper.make_node("Resize", ["m", "", "scales"], ["big"], mode="nearest",
                              coordinate_transformation_mode="asymmetric", nearest_mode="floor"),
             helper.make_node("Max", ["big", "floor"], ["a"]),
             helper.make_node("Clip", ["a", "lo", "hi"], ["b"]),
             helper.make_node("ScatterND", ["b", "where", "zero"], ["s"]),
             helper.make_node("Min", ["s", "cap"], ["t"]),
             helper.make_node("Slice", ["t", "s0", "s4", "axes"], ["u"]),
             helper.make_node("MaxPool", ["u"], ["w"], kernel_shape=[2, 2], strides=[2, 2]),
             helper.make_node("Reshape", ["w", "shape"], ["w2"]),
             helper.make_node("Where", ["mask", "w2", "zero"], ["sel"]),
             helper.make_node("ReduceSum", ["sel"], ["sum"], keepdims=0),
             # the class of the scores against the label
             helper.make_node("Slice", ["x", "s4", "s7", "axes"], ["scores"]),
             helper.make_node("ArgMax", ["scores"], ["k"], axis=0, keepdims=0),
             helper.make_node("Cast", ["k"], ["kf"], to=TensorProto.FLOAT),
             helper.make_node("Slice", ["x", "s7", "s8", "axes"], ["label"]),
             helper.make_node("Equal", ["kf", "label"], ["same"]),
             helper.make_node("Cast", ["same"], ["one"], to=TensorProto.FLOAT),
             helper.make_node("Mul", ["one", "sum"], ["y"])]
    return model(nodes, [("x", [8])], [("y", [1])], init)


def cast_net():
    """y = Cast(Cast(x, int64), float) of x (1,)."""
    nodes = [helper.make_node("Cast", ["x"], ["k"], to=TensorProto.INT64),
             helper.make_node("Cast", ["k"], ["y"], to=TensorProto.FLOAT)]
    return model(nodes, [("x", [1])], [("y", [1])], {})


def div_net():
    """y = 1 / x of x (1,)."""
    nodes = [helper.make_node("Div", ["one", "x"], ["y"])]
    return model(nodes, [("x", [1])], [("y", [1])], {"one": np.array([1.0], np.float32)})

# ----------------------------------------  END OF CODE  ----------------------------------------- #
