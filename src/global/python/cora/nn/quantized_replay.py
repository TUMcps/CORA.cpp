"""quantized_replay - onnxruntime's output of an int8-quantized network as an AVX2 CPU computes it

onnxruntime with all graph optimizations (the VNN-COMP scoring's session) fuses a quantized
network's DequantizeLinear, Conv / MatMul / Gemm, QuantizeLinear chains into QLinearConv,
QLinearMatMul and QGemm of uint8 activations and int8 weights. MLAS computes their products on a
CPU with AVX2 but without VNNI (the scoring's AMD EPYC) by vpmaddubsw: the products of each pair
k = 2p, 2p + 1 along K (a convolution's K: the kernel position, then the input channel) summed
into int16 with saturation, then the pairs in int32 (MLAS's qgemm_kernel_avx2.cpp,
QgemmU8X8KernelAvx2.S, QgemvU8S8KernelAvx2.S, ConvSymKernelAvx2.S). With VNNI (vpdpbusd) the
sums are exact. A pair of weights of one sign with |b0| + |b1| > 128 can leave int16 (255 * 129 >
32767): the requantized outputs, and a network's output after a few layers, differ between CPUs.
Avx2Replay runs the graph that onnxruntime builds with all optimizations; each such product (a
fused product) apart: its exact int32 accumulator by onnxruntime's MatMulInteger (of the im2col
rows of a convolution, padded with the input's zero point), plus the loss of each saturated pair
(sat16(a0 b0 + a1 b1) - (a0 b0 + a1 b1), a0, a1 the raw uint8 activations), requantized as MLAS
(int32 plus bias to float32, times the float32 scale a_scale b_scale / y_scale, clipped to the
output type less its zero point, rounded half to even, plus the zero point); the other nodes in
onnxruntime between them, in segments. Exact on a CPU of exact products (VNNI: checked once by a
probe); where this CPU's products saturate itself, its onnxruntime is the AVX2 replay already.

Syntax:
          replay = Avx2Replay.of(onnx_path)
          replay = Avx2Replay.of(onnx_path, threads)
          outputs = replay.run(feeds)
          other = replay.surrogate(network)
          other = replay.surrogate(network, budget)

Inputs:
          onnx_path - the ONNX file of the network, .onnx or .onnx.gz
          threads - the threads of the products (default 12)
          feeds - the inputs by name, {"input": x}, as InferenceSession.run(None, feeds) takes them
          network - the OnnxNetwork of the file
          budget - the pair evaluations per sample up to which a product keeps its saturation in
            the surrogate (default SURROGATE_PAIRS)

Outputs:
          replay - the replay, or None if the graph has no quantized operation, no fused product
            may saturate on AVX2, or this CPU's own products saturate; of raises
            NotImplementedError for a fused product that may saturate but that the replay does not
            emulate (int8 activations, groups, per-column weight zero points)
          outputs - the outputs of the graph, a list as InferenceSession.run(None, feeds) gives
          other - a copy of network whose float products add the saturation of their pairs on AVX2,
            differentiable

See also: cora.nn.counterexample, cora.nn.onnx_attack
"""

# Authors:       Claude Opus 5.5
# Written:       29-November-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import functools
import math
import os
import tempfile

import numpy as np


class Avx2Replay:
    """The network's outputs as onnxruntime on an AVX2 CPU computes them (see the module)."""

    def __init__(self, model, fused, threads=12):
        self.model, self.fused, self.threads = model, fused, threads
        self.segments = _segments(model, fused)
        self.stats = {"runs": 0, "saturated": 0}
        self._last = (None, None)  # (feeds, outputs) of the last run: the attack's, confirmed

    @classmethod
    def of(cls, onnx_path, threads=12):
        """The replay of the ONNX file (.onnx or .onnx.gz), or None if its graph has no quantized
        operation, or no fused product of the optimized graph may saturate on AVX2, or this CPU's
        own products saturate (then onnxruntime here computes as AVX2)."""
        from .counterexample import _model_bytes

        data = _model_bytes(onnx_path)
        if not _has_quantized_ops(data):
            return None
        model = _optimized(data)
        inits = _initializers(model)
        fused = [f for f in (_Fused.of(node, inits) for node in model.graph.node) if f]
        if not fused or _host_saturates():
            return None
        _locate(fused, data)
        return cls(model, fused, threads)

    def surrogate(self, network, budget=None):
        """A copy of the OnnxNetwork of the file whose float products (Conv, MatMul, Gemm of a
        DequantizeLinear input) add the saturation of their pairs on AVX2, differentiable
        (OnnxNetwork.adjust): the loss of each pair of the activations as the network computes
        them (not rounded in a float surrogate), times a_scale b_scale; a product of more than
        budget pair evaluations per sample keeps its exact sum (the cost of the gradient)."""
        budget = SURROGATE_PAIRS if budget is None else budget
        other = network.cast(dtype=network.dtype, device="cpu")
        other.adjust = {f.float_output: functools.partial(f.surrogate_loss, budget)
                        for f in self.fused if f.float_output is not None}
        return other

    def run(self, feeds):
        """The graph's outputs (a list, as InferenceSession.run(None, feeds)) of the feeds."""
        key = tuple((name, a.dtype.str, a.shape, a.tobytes())
                    for name, a in sorted((k, np.asarray(v)) for k, v in feeds.items()))
        if key == self._last[0]:
            return list(self._last[1])
        env = dict(feeds)
        self.stats["runs"] += 1
        for segment, then in self.segments:
            segment.run(env, self.threads)
            for f in then:
                env[f.output], saturated = f.compute(env, self.threads)
                self.stats["saturated"] += saturated
        outputs = [env[o.name] for o in self.model.graph.output]
        self._last = (key, outputs)
        return list(outputs)


class _Fused:
    """A fused product of the optimized graph that may saturate on AVX2: QLinearConv (ai.onnx, or
    com.microsoft's of channels_last), QLinearMatMul or QGemm of uint8 activations, constant int8
    weights b (K, N in the packed order), a scalar activation zero point and one weight zero
    point; the pairs of weights that may leave int16 ((k0, k1, n, b0, b1), sorted by n)."""

    def __init__(self, node, kind, attrs, b, consts):
        self.node, self.kind, self.attrs, self.b, self.consts = node, kind, attrs, b, consts
        self.k0, self.k1, self.n, self.b0, self.b1 = _risky_pairs(b.astype(np.int32))
        # the columns with a pair, and each pair's index among them
        self.columns, local = np.unique(self.n, return_inverse=True)
        # the k that the pairs read, and each pair's two among them
        self.needed = np.unique(np.concatenate([self.k0, self.k1]))
        self._tensors(local)
        self.bias_index = {"conv": 8, "gemm": 6}.get(kind, len(node.input))
        self.input, self.output = node.input[0], node.output[0]
        self.session = None
        if kind == "conv":
            self.weight_shape = consts[node.input[3]].shape
            rank = len(self.weight_shape) - 2
            self.kernel = list(self.weight_shape[2:])
            self.strides = list(attrs.get("strides", [1] * rank))
            self.dilations = list(attrs.get("dilations", [1] * rank))
            self.pads = list(attrs.get("pads", [0] * (2 * rank)))
            self.channels_last = bool(attrs.get("channels_last", 0))

    def _tensors(self, local):
        """The pairs' indices and weights as torch tensors."""
        import torch

        self.local = torch.from_numpy(local.astype(np.int64))
        self.i0 = torch.from_numpy(np.searchsorted(self.needed, self.k0))
        self.i1 = torch.from_numpy(np.searchsorted(self.needed, self.k1))
        self.b0 = torch.from_numpy(self.b0)
        self.b1 = torch.from_numpy(self.b1)

    @classmethod
    def of(cls, node, inits):
        """The fused product of the node, or None if it is none, or exact on AVX2 (uint8
        weights, depthwise convolutions: int16 products), or none of its pairs may saturate."""
        kind = {"QLinearConv": "conv", "QLinearMatMul": "matmul", "QGemm": "gemm"}.get(node.op_type)
        if kind is None:
            return None
        names = list(node.input)
        weight, a_zp = inits.get(names[3]), inits.get(names[2])
        if weight is not None and weight.dtype == np.uint8:
            return None  # uint8 x uint8: int16 products in int32 (vpmaddwd), exact
        attrs = {a.name: _attribute(a) for a in node.attribute}
        if kind == "conv" and attrs.get("group", 1) != 1:
            if weight is not None and weight.shape[1] == 1:
                return None  # depthwise: MLAS's depthwise kernels multiply in int16, exact
            raise NotImplementedError("Avx2Replay: a grouped QLinearConv")
        if weight is None:
            if inits.get(names[5]) is not None and inits[names[5]].dtype == np.uint8:
                return None  # a product of two uint8 activations (attention): exact
            raise NotImplementedError(f"Avx2Replay: {node.op_type} of non-constant int8 weights")
        if a_zp is None or a_zp.dtype != np.uint8 or a_zp.size != 1:
            raise NotImplementedError(f"Avx2Replay: {node.op_type} of int8 activations or of a "
                                      "non-constant zero point")
        w_zp = inits.get(names[5])
        if w_zp is None or np.unique(w_zp).size != 1:
            raise NotImplementedError(f"Avx2Replay: {node.op_type} of per-column weight zero "
                                      "points")
        if kind == "conv":
            if attrs.get("auto_pad", "NOTSET") not in ("NOTSET", "VALID"):
                raise NotImplementedError("Avx2Replay: a QLinearConv of auto_pad SAME")
            out_channels, in_channels = weight.shape[:2]
            # K in the packed order: the kernel position, then the input channel
            b = weight.reshape(out_channels, in_channels, -1).transpose(2, 1, 0).reshape(
                -1, out_channels)
        elif kind == "gemm":
            if attrs.get("transA", 0):
                raise NotImplementedError("Avx2Replay: a QGemm of transA")
            b = weight.T if attrs.get("transB", 0) else weight
        else:
            if weight.ndim != 2:
                raise NotImplementedError("Avx2Replay: a QLinearMatMul of batched weights")
            b = weight
        if not np.any(_risky(b.astype(np.int32))[0]):
            return None
        consts = {name: inits[name] for name in names if name in inits}
        return cls(node, kind, attrs, np.ascontiguousarray(b), consts)

    def compute(self, env, threads):
        """(output, number of saturated pairs) of the product on AVX2 for the values env."""
        import torch

        x = np.asarray(env[self.input])
        if self.kind == "conv":
            windows = self._windows(x)
            rows = windows.reshape(windows.shape[0] * math.prod(windows.shape[1:1 + len(
                self.kernel)]), -1)
            shape = [*windows.shape[:1 + len(self.kernel)], self.b.shape[1]]
            # the activations of the pairs, one row per k (uint8, K: kernel position, channel)
            ks = np.unravel_index(self.needed, [*self.kernel, x.shape[-1] if self.channels_last
                                                else x.shape[1]])
            rank = len(self.kernel)
            moved = windows.permute(*range(1 + rank, 2 + 2 * rank), *range(1 + rank))
            pairs = moved[ks].reshape(len(self.needed), -1)
        else:
            rows = torch.from_numpy(np.ascontiguousarray(x.reshape(-1, x.shape[-1])))
            shape = [*x.shape[:-1], self.b.shape[1]]
            pairs = rows.t()[torch.from_numpy(self.needed)].contiguous()
        acc = self._exact(rows.contiguous().numpy(), threads)
        bias = self.node.input[self.bias_index] if len(self.node.input) > self.bias_index else ""
        if bias:
            acc += _value(self.consts, env, bias).astype(np.int32).reshape(1, -1)
        saturated = self._saturate(pairs, acc)
        out = self._requantize(acc, env).reshape(shape)
        if self.kind == "conv" and not self.channels_last:
            out = np.ascontiguousarray(np.moveaxis(out, -1, 1))
        return out, saturated

    def _windows(self, x):
        """The convolution's input x (uint8) as a torch view (batch, output position, kernel
        position, channel), channels last, padded with the input's zero point."""
        import torch

        if not self.channels_last:
            x = np.moveaxis(x, 1, -1)
        rank = len(self.kernel)
        zp = int(self.consts[self.node.input[2]].reshape(-1)[0])
        pad = [(0, 0)] + [(self.pads[i], self.pads[i + rank]) for i in range(rank)] + [(0, 0)]
        xp = torch.from_numpy(np.ascontiguousarray(
            np.pad(x, pad, constant_values=zp) if any(self.pads) else x))
        spatial = xp.shape[1:-1]
        outs = [(spatial[i] - self.dilations[i] * (self.kernel[i] - 1) - 1) // self.strides[i] + 1
                for i in range(rank)]
        st = xp.stride()
        return xp.as_strided(
            [xp.shape[0], *outs, *self.kernel, xp.shape[-1]],
            [st[0], *(st[1 + i] * self.strides[i] for i in range(rank)),
             *(st[1 + i] * self.dilations[i] for i in range(rank)), st[-1]])

    def _exact(self, rows, threads):
        """The exact int32 accumulator (M, N) of the rows: onnxruntime's MatMulInteger with the
        zero points of the product (exact on a CPU of exact products)."""
        if self.session is None:
            import onnxruntime as ort
            from onnx import TensorProto, helper, numpy_helper

            names = self.node.input
            a_zp = self.consts[names[2]].reshape(-1)[:1].reshape(())
            w_zp = self.consts[names[5]].reshape(-1)[:1].reshape(())
            graph = helper.make_graph(
                [helper.make_node("MatMulInteger", ["a", "b", "a_zp", "b_zp"], ["y"])], "exact",
                [helper.make_tensor_value_info("a", TensorProto.UINT8, None)],
                [helper.make_tensor_value_info("y", TensorProto.INT32, None)],
                initializer=[numpy_helper.from_array(self.b, "b"),
                             numpy_helper.from_array(a_zp, "a_zp"),
                             numpy_helper.from_array(w_zp, "b_zp")])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
            model.ir_version = 8
            self.session = ort.InferenceSession(model.SerializeToString(), _options(threads),
                                                providers=["CPUExecutionProvider"])
        return self.session.run(None, {"a": np.ascontiguousarray(rows)})[0]

    def _saturate(self, pairs, acc):
        """Adds each saturated pair's loss to the accumulator (in place); the number of them.
        pairs: the raw activations (uint8, the zero point not taken off, as MLAS multiplies)
        at the needed k, one row each; the pair a0 b0 + a1 b1 clipped to int16, its loss summed
        per column."""
        import torch

        count, size = 0, pairs.shape[1]
        local = torch.zeros(len(self.columns), size, dtype=torch.int32)
        step = max(1, CHUNK_ELEMENTS // max(1, size))
        for start in range(0, len(self.k0), step):
            part = slice(start, start + step)
            s = pairs[self.i0[part]].to(torch.int32)
            s *= self.b0[part, None]
            t = pairs[self.i1[part]].to(torch.int32)
            t *= self.b1[part, None]
            s += t
            loss = s.clamp(-INT16_MAX - 1, INT16_MAX)
            loss -= s
            hits = int(torch.count_nonzero(loss))
            if hits:
                count += hits
                local.index_add_(0, self.local[part], loss)
        if count:
            acc[:, self.columns] += local.numpy().T
        return count

    def surrogate_loss(self, budget, values, out):
        """The float product's output out (torch, one sample) plus the saturation of its pairs on
        AVX2 at the activations values[float_input] (the quantized values of the original graph,
        shifted to the fused product's zero point), times a_scale b_scale; out alone if the
        pairs of this sample exceed budget evaluations."""
        import torch
        import torch.nn.functional as F

        x = values[self.float_input] + self.input_shift
        if self.kind == "conv":
            rank = len(self.kernel)
            channels = x.shape[-rank - 1]
            x = x.reshape(-1, channels, *x.shape[-rank:])
            if any(self.pads):
                pads = [p for i in reversed(range(rank)) for p in (self.pads[i],
                                                                     self.pads[i + rank])]
                x = F.pad(x, pads, value=float(self.consts[self.node.input[2]].reshape(-1)[0]))
            spatial = x.shape[2:]
            outs = [(spatial[i] - self.dilations[i] * (self.kernel[i] - 1) - 1) // self.strides[i]
                    + 1 for i in range(rank)]
            if len(self.k0) * x.shape[0] * math.prod(outs) > budget:
                return out
            position, channel = np.divmod(self.needed, channels)
            rows = []
            for pos in np.unique(position).tolist():
                offsets = np.unravel_index(pos, self.kernel)
                index = (slice(None), slice(None)) + tuple(
                    slice(int(offsets[i]) * self.dilations[i],
                          int(offsets[i]) * self.dilations[i] + self.strides[i] * (outs[i] - 1) + 1,
                          self.strides[i]) for i in range(rank))
                block = x[index].transpose(0, 1).reshape(channels, -1)
                rows.append(block.index_select(0, torch.from_numpy(channel[position == pos])))
            pairs = torch.cat(rows)
        else:
            flat = x.reshape(-1, x.shape[-1])
            if len(self.k0) * flat.shape[0] > budget:
                return out
            pairs = flat.t().index_select(0, torch.from_numpy(self.needed))
        s = pairs.index_select(0, self.i0) * self.b0.to(x.dtype)[:, None]
        s = s + pairs.index_select(0, self.i1) * self.b1.to(x.dtype)[:, None]
        loss = s.clamp(-INT16_MAX - 1, INT16_MAX) - s
        columns = torch.from_numpy(self.columns)
        per_column = torch.zeros(len(self.columns), s.shape[1], dtype=x.dtype).index_add(
            0, self.local, loss)
        total = torch.zeros(self.b.shape[1], s.shape[1], dtype=x.dtype).index_add(
            0, columns, per_column)
        scale = torch.from_numpy(self.float_scale).to(x.dtype)
        if self.kind == "conv":
            # the columns of total by batch, then output position
            change = (total * scale[:, None]).reshape(out.shape[1], out.shape[0], -1)
            change = change.transpose(0, 1).reshape(out.shape)
        else:
            change = (total * scale[:, None]).t().reshape(out.shape)
        return out + change

    def _requantize(self, acc, env):
        """MLAS's requantization of the int32 accumulator (M, N): to float32, times the scale,
        clipped to the output type less the zero point, rounded half to even, plus the zero
        point; a QGemm without y_scale: the float32 product alone."""
        names = list(self.node.input)
        value = functools.partial(_value, self.consts, env)
        a_scale = value(names[1]).astype(np.float32).reshape(-1)[0]
        b_scale = value(names[4]).astype(np.float32).reshape(-1)
        if self.kind == "gemm":
            y_scale = names[7] if len(names) > 7 and names[7] else None
            y_zp = names[8] if len(names) > 8 and names[8] else None
            # ComputeOutputScale: alpha * a_scale * b_scale, then / y_scale (float32)
            scale = np.float32(self.attrs.get("alpha", 1.0)) * a_scale * b_scale
            if y_scale is not None:
                scale = scale / value(y_scale).astype(np.float32).reshape(-1)[0]
        else:
            y_scale, y_zp = names[6], names[7]
            scale = a_scale * b_scale / value(y_scale).astype(np.float32).reshape(-1)[0]
        product = acc.astype(np.float32) * scale.astype(np.float32).reshape(1, -1)
        if y_zp is None:
            return product
        zero = value(y_zp)
        info = np.iinfo(zero.dtype)
        zp = int(zero.reshape(-1)[0])
        clipped = np.clip(product, np.float32(info.min - zp), np.float32(info.max - zp))
        return (np.rint(clipped).astype(np.int32) + zp).astype(zero.dtype)


class _Segment:
    """Nodes of the optimized graph between fused products, one onnxruntime session (made at the
    first run, of the types of the values it reads)."""

    def __init__(self, nodes, inits, outputs, opsets):
        self.nodes, self.inits, self.outputs, self.opsets = nodes, inits, outputs, opsets
        produced = {o for n in nodes for o in n.output}
        self.inputs = sorted({i for n in nodes for i in _node_inputs(n)
                              if i and i not in produced and i not in inits})
        self.session = None

    def run(self, env, threads):
        """Adds the segment's outputs to the values env."""
        if not self.nodes:
            return
        if self.session is None:
            self.session = self._session(env, threads)
        values = self.session.run(self.outputs, {name: env[name] for name in self.inputs})
        env.update(zip(self.outputs, values, strict=True))

    def _session(self, env, threads):
        import onnx
        import onnxruntime as ort
        from onnx import helper

        inputs = [helper.make_tensor_value_info(
            name, helper.np_dtype_to_tensor_dtype(np.asarray(env[name]).dtype), None)
            for name in self.inputs]
        outputs = [helper.make_value_info(name, onnx.TypeProto()) for name in self.outputs]
        graph = helper.make_graph(self.nodes, "segment", inputs, outputs,
                                  initializer=list(self.inits.values()))
        model = helper.make_model(graph, opset_imports=self.opsets)
        model.ir_version = 10
        # the nodes as the scoring's session optimized them, not optimized once more
        return ort.InferenceSession(model.SerializeToString(), _options(threads, optimize=False),
                                    providers=["CPUExecutionProvider"])


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

QUANTIZED_OPS = {"QuantizeLinear", "DequantizeLinear", "QLinearConv", "QLinearMatMul",
                 "ConvInteger", "MatMulInteger", "QGemm", "DynamicQuantizeLinear"}

INT16_MAX = 32767  # vpmaddubsw's int16 saturation
UINT8_MAX = 255
CHUNK_ELEMENTS = 1 << 24  # rows times pairs of one step of the saturation
SURROGATE_PAIRS = 1 << 23  # pair evaluations of a product at most in the saturating surrogate


def _options(threads, optimize=True):
    """The session options of the replay's sessions (as the scoring's: no memory arena)."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = threads
    options.enable_cpu_mem_arena = False
    if not optimize:
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return options


def _has_quantized_ops(data):
    """Whether the serialized model's graph has a quantized operation."""
    import onnx

    model = onnx.load_model_from_string(data)
    return any(node.op_type in QUANTIZED_OPS for node in model.graph.node)


def _optimized(data):
    """The graph that onnxruntime runs with all graph optimizations (the scoring's session)."""
    import onnx
    import onnxruntime as ort

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "optimized.onnx")
        options = ort.SessionOptions()
        options.optimized_model_filepath = path
        options.log_severity_level = 3  # not the warning that NCHWc layouts are CPU-specific
        options.enable_cpu_mem_arena = False
        ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
        return onnx.load(path)


@functools.lru_cache(maxsize=1)
def _host_saturates():
    """Whether this CPU's uint8 x int8 products saturate pairs in int16 as AVX2 does (then its
    onnxruntime computes as AVX2, and MatMulInteger's accumulators would not be exact): the
    pair 255 * 127 + 255 * 127 = 64770 of MatMulInteger."""
    import onnxruntime as ort
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("MatMulInteger", ["a", "b"], ["y"])], "probe",
        [helper.make_tensor_value_info("a", TensorProto.UINT8, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.INT32, [1, 1])],
        initializer=[helper.make_tensor("b", TensorProto.INT8, [4, 1], [127, 127, 0, 0])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    y = session.run(None, {"a": np.array([[UINT8_MAX, UINT8_MAX, 0, 0]], dtype=np.uint8)})[0]
    return int(y.reshape(-1)[0]) != 2 * UINT8_MAX * 127


def _risky(b):
    """Which pairs of rows 2p, 2p + 1 of the weights b (K, N; K padded by a zero row) may leave
    int16 with uint8 activations: both of one sign and 255 (|b0| + |b1|) > 32767 (a pair of
    opposite signs stays within 255 * 128); (pairs, N) booleans, and the pairs b0, b1."""
    rows, columns = b.shape
    padded = np.zeros(((rows + 1) // 2 * 2, columns), dtype=np.int32)
    padded[:rows] = b
    b0, b1 = padded[0::2], padded[1::2]
    return (b0 * b1 > 0) & (UINT8_MAX * (np.abs(b0) + np.abs(b1)) > INT16_MAX), b0, b1


def _risky_pairs(b):
    """(k0, k1, n, b0, b1) of the pairs that may leave int16 (_risky), sorted by the column n."""
    risky, b0, b1 = _risky(b)
    p, n = np.nonzero(risky)
    order = np.argsort(n, kind="stable")
    p, n = p[order], n[order]
    return 2 * p, 2 * p + 1, n, b0[p, n].astype(np.int32), b1[p, n].astype(np.int32)


def _initializers(model):
    """{name: NumPy array} of the model's initializers."""
    from onnx import numpy_helper

    return {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}


def _attribute(attribute):
    """A node attribute's value (strings decoded)."""
    from onnx import helper

    value = helper.get_attribute_value(attribute)
    return value.decode() if isinstance(value, bytes) else value


def _value(consts, env, name):
    """A constant or a computed value of the graph."""
    return np.asarray(consts[name] if name in consts else env[name])


def _node_inputs(node):
    """The names a node reads, those of its subgraphs too."""
    names = list(node.input)
    for attribute in node.attribute:
        graphs = list(attribute.graphs) + ([attribute.g] if attribute.HasField("g") else [])
        for graph in graphs:
            inner = {o for n in graph.node for o in n.output} | {i.name for i in graph.input}
            inner |= {i.name for i in graph.initializer}
            names += [i for n in graph.node for i in _node_inputs(n) if i not in inner]
    return names


def _locate(fused, data):
    """Each fused product's float product in the original graph (float_output: the output of its
    Conv, MatMul or Gemm, whose weights are a DequantizeLinear of the same int8 initializer),
    its activations (float_input: the quantized input of the DequantizeLinear before it), the
    shift of their zero point to the fused product's (input_shift) and a_scale b_scale
    (float_scale, per column; QGemm's alpha too); None where the original graph has none."""
    import onnx
    from onnx import numpy_helper

    graph = onnx.load_model_from_string(data).graph
    inits = {i.name: i for i in graph.initializer}
    producer = {o: n for n in graph.node for o in n.output}
    readers = {}
    for n in graph.node:
        for i in n.input:
            readers.setdefault(i, []).append(n)
    for f in fused:
        f.float_output = f.float_input = None
        weights = [n for n in readers.get(f.node.input[3], []) if n.op_type == "DequantizeLinear"]
        products = [r for d in weights for r in readers.get(d.output[0], [])
                    if r.op_type in ("Conv", "MatMul", "Gemm") and r.input[1] == d.output[0]]
        if len(products) != 1:
            continue
        dq = producer.get(products[0].input[0])
        if dq is None or dq.op_type != "DequantizeLinear" or len(dq.input) < 3:
            continue
        zero = inits.get(dq.input[2])
        if zero is None:
            continue
        if f.node.input[1] not in f.consts or f.node.input[4] not in f.consts:
            continue
        f.float_output, f.float_input = products[0].output[0], dq.input[0]
        fused_zero = int(f.consts[f.node.input[2]].reshape(-1)[0])
        f.input_shift = float(fused_zero - int(numpy_helper.to_array(zero).reshape(-1)[0]))
        a_scale = f.consts[f.node.input[1]].astype(np.float64).reshape(-1)[0]
        b_scale = f.consts[f.node.input[4]].astype(np.float64).reshape(-1)
        alpha = float(f.attrs.get("alpha", 1.0)) if f.kind == "gemm" else 1.0
        f.float_scale = np.broadcast_to(alpha * a_scale * b_scale, (f.b.shape[1],)).copy()


def _segments(model, fused):
    """[(segment, fused products after it)] of the optimized graph: a node's level is the most
    fused products on a path to it (a fused product one more than its inputs); segment L the
    other nodes of level L, then the fused products of level L + 1."""
    by_node = {id(f.node): f for f in fused}
    level, node_level = {}, []
    for node in model.graph.node:
        here = max((level.get(i, 0) for i in _node_inputs(node) if i), default=0)
        here += id(node) in by_node
        node_level.append(here)
        for o in node.output:
            level[o] = here
    top = max(node_level, default=0)
    plain, products = [[] for _ in range(top + 1)], [[] for _ in range(top + 2)]
    readers = {}
    for node, here in zip(model.graph.node, node_level, strict=True):
        if id(node) in by_node:
            products[here].append(by_node[id(node)])
        else:
            plain[here].append(node)
        tag = -1 if id(node) in by_node else here
        for i in _node_inputs(node):
            readers.setdefault(i, set()).add(tag)
    graph_outputs = {o.name for o in model.graph.output}
    inits = {i.name: i for i in model.graph.initializer}
    out = []
    for here in range(top + 1):
        nodes = plain[here]
        # every value it makes that a fused product, a later segment or the graph reads
        outputs = [o for n in nodes for o in n.output
                   if o in graph_outputs or readers.get(o, set()) - {here}]
        used = {i for n in nodes for i in _node_inputs(n)}
        segment = _Segment(nodes, {k: v for k, v in inits.items() if k in used}, outputs,
                           list(model.opset_import))
        out.append((segment, products[here + 1]))
    return out

# ----------------------------------------  END OF CODE  ----------------------------------------- #
