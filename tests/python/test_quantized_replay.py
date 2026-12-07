"""test_quantized_replay - the AVX2 replay of int8-quantized networks against an independent model

Small QDQ networks (uint8 activations, int8 weights of pairs that leave int16): a MatMul, a
1-D convolution of three input channels (its pairs across kernel positions, padding, stride 2)
and a Gemm with bias. onnxruntime fuses them into QLinearMatMul, QLinearConv and QGemm; the
replay's outputs equal a NumPy model of MLAS's AVX2 arithmetic written here from the rules
(pairs k = 2p, 2p + 1 summed with int16 saturation, K of a convolution by kernel position, then
channel; requantized in float32, rounded half to even), and differ from this CPU's onnxruntime
where pairs saturate (exact products: VNNI). The saturating surrogate (OnnxNetwork.adjust) gives
the same outputs. A float network, and weights that cannot saturate, have no replay; the robust
check (RobustWitness) adds the replay to an int8 network only, and the ONNX attack takes no point
that AVX2 replays outside the unsafe set (Y_0 >= 1000, 512 on AVX2), but one inside (Y_0 >= 500).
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
    import onnx  # noqa: F401
    import onnxruntime as ort
    import torch
    from onnx import TensorProto, helper, numpy_helper
except ImportError:
    raise unittest.SkipTest("needs onnx, onnxruntime and torch") from None

import cora.nn.counterexample as ce
from cora.nn.onnx_network import OnnxNetwork
from cora.nn.quantized_replay import Avx2Replay, _host_saturates
from cora.nn.vnnlib import parse_vnnlib


class Replay(unittest.TestCase):
    """The replay's outputs against the NumPy model of AVX2, and the cases without a replay."""

    def setUp(self):
        if _host_saturates():
            self.skipTest("this CPU's own products saturate: no replay (its onnxruntime is AVX2)")
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.rng = np.random.default_rng(1)

    def path(self, name):
        return os.path.join(self.dir.name, name)

    def check(self, path, feeds, expected):
        """The replay of the file equals expected, and this CPU's onnxruntime does not."""
        replay = Avx2Replay.of(path)
        self.assertIsNotNone(replay)
        y = replay.run(feeds)[0]
        np.testing.assert_array_equal(y, expected)
        self.assertGreater(replay.stats["saturated"], 0)
        host = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, feeds)[0]
        self.assertFalse(np.array_equal(host, expected))
        return replay

    def test_matmul(self):
        w = self.rng.choice(np.int8([127, 120, 90, -100, -127, 3]), size=(9, 4))
        matmul_model(self.path("m.onnx"), w)
        x = self.rng.uniform(150.0, 255.0, size=(5, 9)).astype(np.float32)
        q = quantize(x, 1.0, 0)
        expected = dequantize(requantize(avx2_matmul(q, w), 1.0 * W_SCALE / Y_SCALE, Y_ZERO),
                              Y_SCALE, Y_ZERO)
        replay = self.check(self.path("m.onnx"), {"x": x}, expected)
        # the saturating surrogate, rounding as the network: the same outputs (exact scales)
        net = OnnxNetwork.load(self.path("m.onnx"))
        with torch.no_grad():
            y = replay.surrogate(net)(torch.from_numpy(x)).numpy()
        np.testing.assert_array_equal(y.reshape(expected.shape), expected)

    def test_conv(self):
        w = self.rng.choice(np.int8([127, 110, 80, -127, -115, 0]), size=(16, 3, 5))
        conv_model(self.path("c.onnx"), w)
        x = self.rng.uniform(100.0, 255.0, size=(1, 3, 23)).astype(np.float32)
        q = quantize(x, 1.0, 0)
        expected = dequantize(requantize(avx2_conv(q, w, pad=2, stride=2), W_SCALE / Y_SCALE,
                                         Y_ZERO), Y_SCALE, Y_ZERO)
        self.check(self.path("c.onnx"), {"x": x}, expected)

    def test_gemm(self):
        w = self.rng.choice(np.int8([127, 125, -126, -127, 64]), size=(6, 10))  # (N, K)
        bias = self.rng.integers(-5000, 5000, size=6).astype(np.int32)
        gemm_model(self.path("g.onnx"), w, bias)
        x = self.rng.uniform(180.0, 255.0, size=(1, 10)).astype(np.float32)
        q = quantize(x, 1.0, 0)
        acc = avx2_matmul(q, w.T) + bias
        expected = dequantize(requantize(acc, 1.0 * W_SCALE / Y_SCALE, Y_ZERO), Y_SCALE, Y_ZERO)
        self.check(self.path("g.onnx"), {"x": x}, expected)

    def test_no_replay(self):
        # weights of one sign whose pairs stay within int16 (255 * 128): none
        matmul_model(self.path("small.onnx"), np.full((9, 4), 64, dtype=np.int8))
        self.assertIsNone(Avx2Replay.of(self.path("small.onnx")))
        # a float network: none, and the robust check as before (its three replays)
        float_model(self.path("f.onnx"))
        self.assertIsNone(Avx2Replay.of(self.path("f.onnx")))
        self.assertIsNone(ce.avx2_replay(self.path("f.onnx"), OnnxNetwork.load(self.path("f.onnx"))))
        prop = parse_vnnlib(PROPERTY, 2, 1)
        verdict = ce.RobustWitness(self.path("f.onnx"), prop).check(np.float32([0.5, 0.5]))[2]
        self.assertEqual(set(verdict["margins"]), {"ort", "ort_no_opt", "float64"})

    def test_robust_check(self):
        # an int8 network: the robust check replays it on AVX2 too
        w = np.int8([[127], [120]])
        matmul_model(self.path("r.onnx"), w)
        prop = parse_vnnlib(PROPERTY, 2, 1)
        x = np.float32([250.0, 251.0])
        rw = ce.RobustWitness(self.path("r.onnx"), prop, OnnxNetwork.load(self.path("r.onnx")))
        self.assertIsNotNone(rw.avx2)
        ys = rw.outputs(rw.written(x))
        q = quantize(x[None], 1.0, 0)
        expected = dequantize(requantize(avx2_matmul(q, w), W_SCALE / Y_SCALE, Y_ZERO), Y_SCALE,
                              Y_ZERO)
        np.testing.assert_array_equal(ys["avx2"], expected.reshape(-1).astype(np.float64))
        self.assertIn("avx2", rw.judge(rw.written(x), ys)["margins"])

    def test_attack(self):
        # (250, 251) . (127, 120) = 61870: Y_0 1024 here, 512 on AVX2 (the pair at 32767)
        from cora.nn.onnx_attack import OnnxAttack

        matmul_model(self.path("a.onnx"), np.int8([[127], [120]]))
        net = OnnxNetwork.load(self.path("a.onnx"))
        for bound, found in ((1000.0, False), (500.0, True)):
            prop = parse_vnnlib(property_text(250.0, 251.0, bound), 2, 1)
            attack = OnnxAttack(self.path("a.onnx"), prop, net)
            self.assertIsNotNone(attack.avx2)
            x, _, stats = attack.run(time.monotonic() + 3.0, lambda point: np.zeros(1))
            self.assertEqual(x is not None, found, stats)
            self.assertEqual(stats["onnx_attack_avx2_rejected"] > 0, not found, stats)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

W_SCALE = 1.0 / 64  # exact scales: the float surrogate's products are exact too
Y_SCALE = 256.0
Y_ZERO = 128


def property_text(lo, hi, bound):
    """The VNN-LIB 1.0 property x in [lo, hi]^2, Y_0 >= bound."""
    return ("(declare-const X_0 Real)\n(declare-const X_1 Real)\n(declare-const Y_0 Real)\n"
            + "".join(f"(assert (>= X_{i} {lo!r}))\n(assert (<= X_{i} {hi!r}))\n"
                      for i in range(2))
            + f"(assert (>= Y_0 {bound!r}))\n")


PROPERTY = property_text(0.0, 255.0, -1e6)


def quantize(x, scale, zero):
    """QuantizeLinear to uint8 (round half to even)."""
    return np.clip(np.rint(x / scale) + zero, 0, 255).astype(np.int64)


def dequantize(q, scale, zero):
    """DequantizeLinear of a uint8 tensor, in float32."""
    return ((q.astype(np.float32) - np.float32(zero)) * np.float32(scale)).astype(np.float32)


def requantize(acc, scale, zero):
    """MLAS's requantization: float32(acc) times the float32 scale, clipped, rounded half to
    even, plus the zero point (uint8)."""
    product = acc.astype(np.float32) * np.float32(scale)
    return np.rint(np.clip(product, np.float32(-zero), np.float32(255 - zero))).astype(
        np.int64) + zero


def avx2_matmul(q, w):
    """sum_p sat16(q[:, 2p] w[2p] + q[:, 2p + 1] w[2p + 1]) of uint8 rows q (M, K) and int8
    weights w (K, N), K padded by a zero row (vpmaddubsw, then vpmaddwd)."""
    k = q.shape[-1]
    if k % 2:
        q = np.concatenate([q, np.zeros((*q.shape[:-1], 1), dtype=q.dtype)], axis=-1)
        w = np.concatenate([w, np.zeros((1, w.shape[1]), dtype=w.dtype)])
    q, w = q.astype(np.int64), w.astype(np.int64)
    pairs = q[..., 0::2, None] * w[0::2] + q[..., 1::2, None] * w[1::2]
    return np.clip(pairs, -32768, 32767).sum(axis=-2)


def avx2_conv(q, w, pad, stride):
    """The 1-D convolution (1, C, L) of int8 weights w (O, C, k) on AVX2: im2col rows by kernel
    position, then channel, padded with the zero point (0 here), then avx2_matmul."""
    _, channels, length = q.shape
    out_channels, _, kernel = w.shape
    xp = np.pad(q[0], [(0, 0), (pad, pad)])
    outs = (length + 2 * pad - kernel) // stride + 1
    rows = np.stack([xp[:, o * stride : o * stride + kernel].T.reshape(-1) for o in range(outs)])
    b = w.transpose(2, 1, 0).reshape(kernel * channels, out_channels)
    return avx2_matmul(rows, b).T[None]


def save(path, nodes, inputs, outputs, inits):
    graph = helper.make_graph(nodes, "net", inputs, outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    with open(path, "wb") as out:
        out.write(model.SerializeToString())


def constants(w):
    """The scales and zero points of the QDQ networks, and the int8 weights."""
    return [numpy_helper.from_array(np.float32(1.0), "a_scale"),
            numpy_helper.from_array(np.uint8(0), "a_zero"),
            numpy_helper.from_array(np.asarray(w, dtype=np.int8), "w"),
            numpy_helper.from_array(np.float32(W_SCALE), "w_scale"),
            numpy_helper.from_array(np.int8(0), "w_zero"),
            numpy_helper.from_array(np.float32(Y_SCALE), "y_scale"),
            numpy_helper.from_array(np.uint8(Y_ZERO), "y_zero")]


def qdq(product):
    """x -> Q -> DQ, the weights' DQ, the product, then Q -> DQ -> y."""
    return [helper.make_node("QuantizeLinear", ["x", "a_scale", "a_zero"], ["xq"]),
            helper.make_node("DequantizeLinear", ["xq", "a_scale", "a_zero"], ["xf"]),
            helper.make_node("DequantizeLinear", ["w", "w_scale", "w_zero"], ["wf"]),
            product,
            helper.make_node("QuantizeLinear", ["p", "y_scale", "y_zero"], ["yq"]),
            helper.make_node("DequantizeLinear", ["yq", "y_scale", "y_zero"], ["y"])]


def matmul_model(path, w):
    save(path, qdq(helper.make_node("MatMul", ["xf", "wf"], ["p"])),
         [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, w.shape[0]])],
         [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, w.shape[1]])], constants(w))


def conv_model(path, w):
    save(path, qdq(helper.make_node("Conv", ["xf", "wf"], ["p"], pads=[2, 2], strides=[2])),
         [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, w.shape[1], 23])],
         [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)], constants(w))


def gemm_model(path, w, bias):
    # the bias as int32 of scale a_scale w_scale, as quantizers write it
    nodes = qdq(helper.make_node("Gemm", ["xf", "wf", "bf"], ["p"], transB=1))
    nodes.insert(3, helper.make_node("DequantizeLinear", ["b", "b_scale"], ["bf"]))
    inits = constants(w) + [numpy_helper.from_array(bias, "b"),
                            numpy_helper.from_array(np.float32(W_SCALE), "b_scale")]
    save(path, nodes, [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, w.shape[1]])],
         [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, w.shape[0]])], inits)


def float_model(path):
    w = numpy_helper.from_array(np.float32([[1.0], [2.0]]), "w")
    save(path, [helper.make_node("MatMul", ["x", "w"], ["y"])],
         [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
         [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1])], [w])


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
