"""onnx_network - an ONNX network as a batched torch function, and as a cora.nn.NeuralNetwork

The graph of an ONNX file runs node by node on torch tensors with a leading batch axis, on any
device and in any float dtype (float32 for the search, float64 for re-checks). Points are rows
(B, n) of the flattened input (C order), outputs rows (B, m). A graph that is a chain of affine
maps and element-wise activations lowers to a cora.nn.NeuralNetwork: each affine part becomes one
dense linear layer, its matrix the image of the unit vectors with the additive constants dropped
(so a plain Gemm keeps its weights bit for bit), its bias the image of zero. A graph with
convolutions or two branches joined by an Add (a ResNet) lowers layer by layer, a branch as a
residual input of a layer; a MaxPool as max(a, b) = b + relu(a - b), pairwise over its window.
Setting `net.adjust = {"out": f}` changes the output of the node `out` to f(values, output); the
AVX2 saturation of cora.nn.quantized_replay's surrogate uses it.

Syntax:
          net = OnnxNetwork.load(path)
          net = OnnxNetwork.load(path, dtype)
          net = OnnxNetwork.load(path, dtype, device)
          y = net(x)
          net64 = net.cast(dtype)
          net64 = net.cast(dtype, device)
          nn, why = net.to_neural_network()
          steps, why = net.layers()

Inputs:
          path - an .onnx or .onnx.gz file; a network of several inputs takes them joined, flat, in
            the graph's order (net.inputs: their names and shapes)
          dtype - the float dtype of the weights (default torch.float32)
          device - the device of the weights (default "cpu")
          x - the points, rows of the flattened input in C order (B, n)

Outputs:
          y - the outputs of the points, with autograd on (B, m)
          net64 - the same graph in another dtype or on another device
          nn - the network as a cora.nn.NeuralNetwork in float64, None with the reason in why
          steps - the network's layers in order, in float64: a linear layer as its spec (a pair
            (W, b) or a dict), an activation as its name; cora_layers makes them layer objects
          why - None, or the reason the graph does not lower: it is no chain of affine maps and
            activations, a node fails to lower, or max_elements would be exceeded

See also: cora.nn.vnnlib, cora.nn.verify, docs/nn_verification.md
"""

# Authors:       Claude Opus 5.5
# Written:       21-November-2026
# Last update:   14-December-2026 (the network as one list of steps, cora_layers)
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import codecs
import gzip
import math

import numpy as np
import torch
import torch.nn.functional as F


class OnnxNetwork:
    """An ONNX graph run node by node on batched torch tensors; the constants are in one dtype and
    on one device, loaded once and reused across attacks and bounds."""

    def __init__(self, model, dtype=torch.float32, device="cpu"):
        from onnx import numpy_helper

        graph = model.graph
        self.dtype, self.device = dtype, torch.device(device)
        self.straight_through = False  # a QuantizeLinear's round as the identity for gradients
        self.float_surrogate = False  # a QuantizeLinear as x / scale + zero (no round, no clip)
        self.adjust = {}  # {node output: f(values, output)}: a node's output changed by f
        initializers = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
        inputs = [i for i in graph.input if i.name not in initializers]
        if not inputs or len(graph.output) < 1:
            raise ValueError(f"OnnxNetwork: an input expected, got {[i.name for i in inputs]}")
        # each ONNX input (name, shape), in the graph's order (VNN-LIB 2.0 declares them so)
        self.inputs = [(i.name, _dims(i)) for i in inputs]
        self.input_name, self.output_name = inputs[0].name, graph.output[0].name
        self.input_shape, self.output_shape = _dims(inputs[0]), _dims(graph.output[0])
        self.input_onnx_dtype = inputs[0].type.tensor_type.elem_type
        # the constants: float ones in the network's dtype, integer ones (shapes, axes) as int64
        self.constants = {name: self._tensor(a) for name, a in initializers.items()}
        self.nodes = []
        if len(inputs) > 1:
            # several inputs: one flat input of all of them (without a batch axis), each a Slice
            # of it reshaped to its shape (smart_turn's audio and video)
            self.input_name = JOINED_INPUT
            self.input_shape = [sum(math.prod(shape) for _, shape in self.inputs)]
            at = 0
            for name, shape in self.inputs:
                size, flat = math.prod(shape), f"{JOINED_INPUT}/{name}"
                self.constants[flat + "/shape"] = torch.tensor(shape, dtype=torch.int64,
                                                               device=self.device)
                self.nodes += [("Slice", [JOINED_INPUT], [flat],
                                {"starts": [at], "ends": [at + size], "axes": [0]}),
                               ("Reshape", [flat, flat + "/shape"], [name], {})]
                at += size
        self.num_inputs, self.num_outputs = (
            math.prod(self.input_shape),
            math.prod(self.output_shape),
        )
        types = {name: a.dtype.name for name, a in initializers.items()}  # before the int64
        for node in graph.node:
            attrs = _attributes(node)
            if node.op_type == "Constant":
                value = numpy_helper.to_array(attrs["value"])
                self.constants[node.output[0]] = self._tensor(value)
                types[node.output[0]] = value.dtype.name
                continue
            if node.op_type == "QuantizeLinear":
                # the range of the zero point's type (lost in the int64 constants), uint8 without
                zero = node.input[2] if len(node.input) > 2 and node.input[2] else None
                attrs["range"] = QUANTIZED_RANGES[types.get(zero, "uint8")]
            self.nodes += _split_as_slices(node.op_type, list(node.input), list(node.output),
                                           attrs, self.constants)
        self.opset = max(
            (o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), default=13
        )

    @classmethod
    def load(cls, path, dtype=torch.float32, device="cpu"):
        """The network of the file, its weights in dtype on device."""
        return cls(_load_model(path), dtype=dtype, device=device)

    def cast(self, dtype=None, device=None):
        """The same network in another dtype or on another device (a copy of the constants)."""
        other = object.__new__(type(self))
        other.__dict__.update(self.__dict__)
        other.dtype = dtype or self.dtype
        other.device = torch.device(device) if device is not None else self.device
        other.constants = {
            k: (v.to(other.device, other.dtype) if v.is_floating_point() else v.to(other.device))
            for k, v in self.constants.items()
        }
        return other

    def activation_elements(self):
        """The number of elements of all values of one sample (the memory of a forward pass)."""
        with torch.no_grad():
            values = dict(self.constants)
            values[self.input_name] = torch.zeros(
                self.input_shape, dtype=self.dtype, device=self.device
            )
            total = 0
            for op, ins, outs, attrs in self.nodes:
                result = self._run(op, [values[name] if name else None for name in ins], attrs)
                for name, value in zip(
                    outs, result if isinstance(result, tuple) else (result,), strict=False
                ):
                    values[name] = value
                    total += value.numel() if value.is_floating_point() else 0
        return total

    def op_types(self):
        """The set of ONNX operators of the graph (Constant nodes are folded)."""
        return {op for op, _, _, _ in self.nodes}

    def fold_fixed_inputs(self, lo, hi):
        """The network on the inputs of the interval [lo, hi] (flat), each value that reads only
        inputs with lo = hi a constant (an input's mask, nn4sys' mscn: then a product with it or a
        quotient by its sum is linear); equal to this one on the interval. The values are computed
        at the interval's center in float64; which entries read a free input follows each node: a
        data move moves the mask, an element-wise node joins its arguments', any other node makes
        its whole output free."""
        net = self.cast(torch.float64)
        free = torch.as_tensor(np.asarray(hi) > np.asarray(lo)).reshape(self.input_shape)
        center = (np.asarray(lo, dtype=np.float64) + np.asarray(hi, dtype=np.float64)) / 2
        values = dict(net.constants)
        values[self.input_name] = torch.as_tensor(center).reshape(self.input_shape)
        masks = {self.input_name: free}
        nodes, constants = [], dict(self.constants)
        for op, ins, outs, attrs in net.nodes:
            out = net._run(op, [values.get(n) if n else None for n in ins], attrs)
            out = out if isinstance(out, tuple) else (out,)
            if any(bool(masks[n].any()) for n in ins if n in masks):
                out_masks = _masks(net, op, ins, attrs, values, masks, out)
            else:
                out_masks = [torch.zeros(v.shape, dtype=torch.bool) for v in out]
            # an output without a free entry is a constant in the network's dtype; the node stays
            # if it has another output
            for name, value, mask in zip(outs, out, out_masks, strict=False):
                values[name] = value
                if bool(mask.any()):
                    masks[name] = mask
                else:
                    constants[name] = value.to(self.dtype) if value.is_floating_point() else value
            if any(name in masks for name in outs):
                nodes.append((op, ins, [n if n in masks else "" for n in outs], attrs))
        other = object.__new__(type(self))
        other.__dict__.update(self.__dict__)
        other.nodes, other.constants = nodes, constants
        return other

    def product_inputs(self):
        """The flat input entries whose values make each product of two values that depend on
        the input linear once they are fixed (fold_fixed_inputs): the divisor of a Div, the factor
        of a Mul or MatMul that reads fewer inputs (nn4sys' mscn: the masks). A value moved from the
        input by data moves alone reads the entries it moves; any other value the union of its
        arguments'."""
        net = self.cast(torch.float64, "cpu")
        n = self.num_inputs
        # the values at the input 0 (the shapes and constants that the moves take)
        values = dict(net.constants)
        values[self.input_name] = torch.zeros(self.input_shape, dtype=torch.float64)
        # where each entry of a moved value comes from (input index + 1), and what each value reads
        origin = {self.input_name: torch.arange(1, n + 1, dtype=torch.float64).reshape(
            self.input_shape)}
        reads = {self.input_name: np.ones(n, dtype=bool)}
        needed = np.zeros(n, dtype=bool)
        for op, ins, outs, attrs in net.nodes:
            out = net._run(op, [values.get(name) if name else None for name in ins], attrs)
            for name, v in zip(outs, out if isinstance(out, tuple) else (out,), strict=False):
                values[name] = v
            # a shape reads no entry
            linked = [name for name in ins if name in reads] if op != "Shape" else []
            if not linked:
                continue
            if op in ("Mul", "Div", "MatMul") and len(ins) == 2 and len(set(linked)) == 2:
                a, b = (reads[name] for name in ins)
                needed |= b if op == "Div" or b.sum() <= a.sum() else a
            union = np.logical_or.reduce([reads[name] for name in linked])
            moved = None
            data = ins if op == "Concat" else ins[:1]
            if op in MASK_MOVES and all(name in origin and name in data for name in linked):
                args = [origin[name] if name in origin else values.get(name) if name else None
                        for name in ins]
                if op == "Concat":
                    args = [a if name in origin else torch.zeros_like(a)
                            for a, name in zip(args, ins, strict=True)]
                moved = net._run(op, args, attrs)
                moved = moved if isinstance(moved, tuple) else (moved,)
            for k, name in enumerate(outs):
                if not name:
                    continue
                if moved is None:
                    reads[name] = union
                    continue
                origin[name] = moved[k]
                read = np.zeros(n, dtype=bool)
                index = moved[k].reshape(-1).round().long()
                read[(index[index > 0] - 1).numpy()] = True
                reads[name] = read
        return np.flatnonzero(needed)

    def __call__(self, x):
        """The outputs (B, m) of the rows x (B, n), in the network's dtype."""
        x = x.to(self.device, self.dtype)
        # one sample of the declared shape per row, the rows by torch.func.vmap
        y = torch.func.vmap(self._sample)(x.reshape(x.shape[0], *self.input_shape))
        return y.reshape(x.shape[0], -1)

    def _sample(self, x):
        """The graph on one input of the declared shape, as ONNX defines it."""
        values = dict(self.constants)
        values[self.input_name] = x
        for op, ins, outs, attrs in self.nodes:
            args = [values[name] if name else None for name in ins]
            result = self._run(op, args, attrs)
            if outs and outs[0] in self.adjust:
                result = self.adjust[outs[0]](values, result)
            for name, value in zip(
                outs, result if isinstance(result, tuple) else (result,), strict=False
            ):
                values[name] = value
        return values[self.output_name]

    def to_neural_network(self, max_elements=2**27):
        """(cora.nn.NeuralNetwork in float64, None), or (None, why) for a graph that is no chain of
        affine maps and relu/sigmoid/tanh; max_elements caps the unit-vector batches."""
        steps, why = self.layers(max_elements)
        return (_cora_nn().NeuralNetwork(cora_layers(steps)), None) if steps else (None, why)

    def layers(self, max_elements=2**27, drop_output_softmax=False):
        """(steps, None) of the network in float64, or (None, why): its layers in order, a linear
        one as its spec, an activation as its name (cora_layers makes them layer objects). A chain
        without a Conv or an AveragePool as dense layers (W, b); else one layer per linear node
        (conv2d, gather and dense dicts, never a matrix of a convolution), with the graph keys of a
        residual connection. drop_output_softmax lowers a Softmax that
        makes the output as the identity (it keeps the order of the outputs: a property that only
        compares outputs holds for the logits iff for the probabilities); dropped_softmax tells."""
        self.dropped_softmax = False
        last = self.nodes[-1] if self.nodes else None
        softmax = last and last[0] == "Softmax" and last[2][0] == self.output_name
        if drop_output_softmax and softmax:
            # the logits as the output, then the graph as it is
            nodes, output = self.nodes, self.output_name
            self.nodes, self.output_name, self.dropped_softmax = nodes[:-1], last[1][0], True
            try:
                return self.layers(max_elements)
            finally:
                self.nodes, self.output_name, self.dropped_softmax = nodes, output, True
        if not any(op in STRUCTURED_OPS for op, _, _, _ in self.nodes):
            dense, why = self.dense_layers(max_elements)
            # a graph (two branches joined, a product of two values) goes layer by layer
            if dense or not any(
                r in why
                for r in ("joins two", "of two values", "fails to lower", "Softmax", "max_elements",
                          "Reduce", "Div by a value", "LeakyRelu")
            ):
                return dense, why
        try:
            return self._lower_structured(), None
        except (_NotAChain, NotImplementedError) as reason:
            return None, str(reason)
        except (TypeError, ValueError, RuntimeError, IndexError) as error:  # a node we cannot run
            return None, f"a node fails to lower: {type(error).__name__}: {error}"

    def dense_layers(self, max_elements=2**27):
        """(steps, None) of the chain in float64, its dense layers (W, b) and the activations'
        names in order, or (None, why)."""
        try:
            return self._lower(max_elements), None
        except _NotAChain as reason:
            return None, str(reason)
        except (TypeError, ValueError, RuntimeError, IndexError) as error:  # a node we cannot run
            return None, f"a node fails to lower: {type(error).__name__}: {error}"

    # ----------------------------------------------------------------------------- internals

    def _tensor(self, array):
        """A constant as a torch tensor: floats in the network's dtype, the rest as int64."""
        t = torch.from_numpy(np.array(array, copy=True))
        if t.is_floating_point():
            return t.to(self.device, self.dtype)
        return t.to(self.device, torch.int64) if t.dtype != torch.bool else t.to(self.device)

    def _run(self, op, args, attrs):
        """One node on its input values."""
        handler = getattr(self, "_op_" + op, None)
        if handler is None:
            raise NotImplementedError(f"OnnxNetwork: the operator {op} is not supported")
        return handler(args, attrs)

    # NOLINTBEGIN(naming): the handlers carry the ONNX operator names (_run dispatches on them)
    # element-wise and arithmetic ------------------------------------------------------------
    def _op_Add(self, a, _):
        return a[0] + a[1]

    def _op_Sub(self, a, _):
        return a[0] - a[1]

    def _op_Mul(self, a, _):
        return a[0] * a[1]

    def _op_Div(self, a, _):
        return a[0] / a[1]

    def _op_Neg(self, a, _):
        return -a[0]

    def _op_Sign(self, a, _):
        return torch.sign(a[0])

    def _op_Exp(self, a, _):
        return torch.exp(a[0])

    def _op_Floor(self, a, _):
        return torch.floor(a[0])

    def _op_Pow(self, a, _):
        return torch.pow(a[0], a[1])

    def _op_Square(self, a, _):  # Pow(x, 2) as the loader names it (_split_as_slices)
        return a[0] * a[0]

    def _op_Cube(self, a, _):  # Pow(x, 3) as the loader names it (_split_as_slices)
        return a[0] * a[0] * a[0]

    def _op_Erf(self, a, _):
        return torch.erf(a[0])

    def _op_Sqrt(self, a, _):
        return torch.sqrt(a[0])

    def _op_QuantizeLinear(self, a, attrs):
        # saturate(round(x / scale) + zero point), round half to even, the range of the zero
        # point's type (the loader's "range": uint8 without one); kept as floats of the network's
        # dtype (the integers are exact), the round straight through for gradients if asked
        x, scale = a[0], a[1]
        zero = a[2].to(x.dtype) if len(a) > 2 and a[2] is not None else 0.0
        shape = _per_axis(scale, x, attrs)
        t = x / scale.to(x.dtype).reshape(shape)
        if self.float_surrogate:
            # the float network the quantization approximates: smooth, for an attack's gradient
            return t + (zero.reshape(shape) if torch.is_tensor(zero) else zero)
        q = torch.round(t)
        if self.straight_through:
            q = t + (q - t).detach()
        low, high = attrs.get("range", (0, 255))
        return torch.clamp(q + (zero.reshape(shape) if torch.is_tensor(zero) else zero), low, high)

    def _op_DequantizeLinear(self, a, attrs):
        # (x - zero point) * scale, per tensor or along the axis
        x = a[0].to(self.dtype) if not a[0].is_floating_point() else a[0]
        shape = _per_axis(a[1], x, attrs)
        zero = a[2].to(x.dtype).reshape(shape) if len(a) > 2 and a[2] is not None else 0.0
        return (x - zero) * a[1].to(x.dtype).reshape(shape)

    def _op_Sin(self, a, _):
        return torch.sin(a[0])

    def _op_Cos(self, a, _):
        return torch.cos(a[0])

    def _op_Equal(self, a, _):
        return torch.eq(a[0], a[1])

    def _op_Where(self, a, _):
        return torch.where(a[0], a[1], a[2])

    def _op_Expand(self, a, _):
        # ONNX's Expand broadcasts both ways: the shape's 1s keep the value's sizes
        shape = [int(v) for v in a[1].tolist()]
        return a[0] * torch.ones(shape, dtype=a[0].dtype, device=a[0].device)

    def _op_ReduceSum(self, a, attrs):
        # the axes from the input (opset 13) or the attribute; none: all (or noop_with_empty_axes)
        axes = a[1] if len(a) > 1 and a[1] is not None else attrs.get("axes")
        keep = bool(attrs.get("keepdims", 1))
        if axes is None or len(axes) == 0:
            if attrs.get("noop_with_empty_axes", 0):
                return a[0]
            return a[0].sum(dim=tuple(range(a[0].dim())), keepdim=keep)
        return a[0].sum(dim=tuple(int(x) for x in axes), keepdim=keep)

    def _op_ReduceMean(self, a, attrs):
        # the mean over the axes (input from opset 18, else the attribute); none: all
        axes = a[1] if len(a) > 1 and a[1] is not None else attrs.get("axes")
        keep = bool(attrs.get("keepdims", 1))
        if axes is None or len(axes) == 0:
            if attrs.get("noop_with_empty_axes", 0):
                return a[0]
            return a[0].mean(dim=tuple(range(a[0].dim())), keepdim=keep)
        return a[0].mean(dim=tuple(int(x) for x in axes), keepdim=keep)

    def _op_Min(self, a, _):
        out = a[0]
        for other in a[1:]:
            out = torch.minimum(out, other)
        return out

    def _op_Max(self, a, _):
        out = a[0]
        for other in a[1:]:
            out = torch.maximum(out, other)
        return out

    def _op_Clip(self, a, attrs):
        # the bounds from the inputs (opset 11), else the attributes; an empty one: no bound
        low = a[1] if len(a) > 1 and a[1] is not None else attrs.get("min")
        high = a[2] if len(a) > 2 and a[2] is not None else attrs.get("max")
        x = a[0]
        if low is not None:
            x = torch.maximum(x, torch.as_tensor(low, dtype=x.dtype, device=x.device))
        if high is not None:
            x = torch.minimum(x, torch.as_tensor(high, dtype=x.dtype, device=x.device))
        return x

    def _op_ArgMax(self, a, attrs):
        # the first index of the largest entry (the last with select_last_index)
        axis, keep = attrs.get("axis", 0), bool(attrs.get("keepdims", 1))
        x = a[0]
        if attrs.get("select_last_index", 0):
            flipped = torch.argmax(torch.flip(x, (axis,)), dim=axis, keepdim=keep)
            return x.shape[axis] - 1 - flipped
        return torch.argmax(x, dim=axis, keepdim=keep)

    def _op_Range(self, a, _):
        start, limit, delta = (v.reshape(()) for v in a[:3])
        return torch.arange(start.item(), limit.item(), delta.item(), dtype=start.dtype,
                            device=start.device)

    def _op_ScatterND(self, a, attrs):
        # data with its entries at the indices (..., k) replaced by the updates
        if attrs.get("reduction", b"none") not in (b"none", "none"):
            raise NotImplementedError("OnnxNetwork: ScatterND with a reduction")
        data, index, updates = a[0], a[1], a[2]
        k = index.shape[-1]
        flat = index.reshape(-1, k)
        out = data.clone()
        out[tuple(flat[:, j] for j in range(k))] = updates.reshape(len(flat), *data.shape[k:])
        return out

    def _op_Relu(self, a, _):
        return torch.relu(a[0])

    def _op_Sigmoid(self, a, _):
        return torch.sigmoid(a[0])

    def _op_Tanh(self, a, _):
        return torch.tanh(a[0])

    def _op_LeakyRelu(self, a, attrs):
        return F.leaky_relu(a[0], attrs.get("alpha", 0.01))

    def _op_Softmax(self, a, attrs):
        return torch.softmax(a[0], dim=attrs.get("axis", -1))

    def _op_Identity(self, a, _):
        return a[0]

    def _op_Dropout(self, a, _):  # inference: the identity
        return a[0]

    def _op_Cast(self, a, attrs):
        from onnx import TensorProto

        to = attrs["to"]
        if to in (TensorProto.FLOAT, TensorProto.DOUBLE, TensorProto.FLOAT16):
            return a[0].to(self.dtype)
        return a[0].to(torch.int64)

    # products ---------------------------------------------------------------------------------
    def _op_MatMul(self, a, _):
        return torch.matmul(a[0], a[1])

    def _op_Gemm(self, a, attrs):
        # Y = alpha A' B' + beta C with A' = A or its transpose, B' the same
        A = a[0].transpose(-1, -2) if attrs.get("transA", 0) else a[0]
        B = a[1].transpose(-1, -2) if attrs.get("transB", 0) else a[1]
        y = A @ B
        if attrs.get("alpha", 1.0) != 1.0:
            y = attrs["alpha"] * y
        if len(a) > 2 and a[2] is not None:
            y = y + (a[2] if attrs.get("beta", 1.0) == 1.0 else attrs["beta"] * a[2])
        return y

    def _op_Conv(self, a, attrs):
        x, w = a[0], a[1]
        bias = a[2] if len(a) > 2 else None
        k = w.dim() - 2
        if attrs.get("auto_pad", b"NOTSET") not in (b"NOTSET", "NOTSET"):
            raise NotImplementedError("OnnxNetwork: Conv with auto_pad")
        pads = list(attrs.get("pads", [0] * (2 * k)))
        symmetric = pads[:k] == pads[k:]
        if not symmetric:
            x = _pool_padding(x, pads, 0.0)
        conv = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}[k]
        return conv(
            x,
            w,
            bias,
            stride=attrs.get("strides", 1),
            padding=pads[:k] if symmetric else 0,
            dilation=attrs.get("dilations", 1),
            groups=attrs.get("group", 1),
        )

    def _op_Upsample(self, a, attrs):
        # nearest only: every entry repeated by the integer scales of the spatial axes
        mode = attrs.get("mode", b"nearest")
        if mode not in (b"nearest", "nearest"):
            raise NotImplementedError("OnnxNetwork: Upsample other than nearest")
        scales = [float(v) for v in (a[1].tolist() if len(a) > 1 else attrs["scales"])]
        return F.interpolate(a[0], scale_factor=scales[2:], mode="nearest")

    def _op_Resize(self, a, attrs):
        # nearest only, by integer scales of the spatial axes with the asymmetric coordinates and
        # the floor (torch's nearest): an Upsample (YOLOv5's)
        mode = attrs.get("mode", b"nearest")
        coords = attrs.get("coordinate_transformation_mode", b"half_pixel")
        rounding = attrs.get("nearest_mode", b"round_prefer_floor")
        if (mode not in (b"nearest", "nearest") or coords not in (b"asymmetric", "asymmetric")
                or rounding not in (b"floor", "floor")):
            raise NotImplementedError("OnnxNetwork: Resize other than nearest, asymmetric, floor")
        if len(a) > 3 and a[3] is not None and a[3].numel():
            sizes = [int(v) for v in a[3].tolist()]
            scales = [s / d for s, d in zip(sizes, a[0].shape, strict=True)]
        else:
            scales = [float(v) for v in a[2].tolist()]
        if scales[:2] != [1.0, 1.0] or any(s != round(s) or s < 1 for s in scales[2:]):
            raise NotImplementedError("OnnxNetwork: Resize by scales other than integers >= 1")
        return F.interpolate(a[0], scale_factor=scales[2:], mode="nearest")

    def _op_ConvTranspose(self, a, attrs):
        x, w = a[0], a[1]
        bias = a[2] if len(a) > 2 else None
        k = w.dim() - 2
        pads = list(attrs.get("pads", [0] * (2 * k)))
        if (
            pads[:k] != pads[k:]
            or attrs.get("output_shape")
            or attrs.get("auto_pad", b"NOTSET")
            not in (
                b"NOTSET",
                "NOTSET",
            )
        ):
            raise NotImplementedError("OnnxNetwork: ConvTranspose with asymmetric pads or a shape")
        conv = {1: F.conv_transpose1d, 2: F.conv_transpose2d, 3: F.conv_transpose3d}[k]
        return conv(
            x,
            w,
            bias,
            stride=attrs.get("strides", 1),
            padding=pads[:k],
            output_padding=attrs.get("output_padding", 0),
            groups=attrs.get("group", 1),
            dilation=attrs.get("dilations", 1),
        )

    def _op_BatchNormalization(self, a, attrs):
        # inference: (x - mean) / sqrt(var + eps) * scale + bias, per channel (axis 1)
        x, scale, bias, mean, var = a[:5]
        shape = [1, -1] + [1] * (x.dim() - 2)
        factor = scale / torch.sqrt(var + attrs.get("epsilon", 1e-5))
        return (x - mean.reshape(shape)) * factor.reshape(shape) + bias.reshape(shape)

    # pooling ------------------------------------------------------------------------------------
    def _op_MaxPool(self, a, attrs):
        x, k = a[0], attrs["kernel_shape"]
        x = _pool_padding(x, list(attrs.get("pads", [])), -math.inf)
        pool = {1: F.max_pool1d, 2: F.max_pool2d, 3: F.max_pool3d}[len(k)]
        return pool(
            x,
            k,
            stride=attrs.get("strides", 1),
            dilation=attrs.get("dilations", 1),
            ceil_mode=bool(attrs.get("ceil_mode", 0)),
        )

    def _op_AveragePool(self, a, attrs):
        x, k = a[0], attrs["kernel_shape"]
        pads = list(attrs.get("pads", []))
        pool = {1: F.avg_pool1d, 2: F.avg_pool2d, 3: F.avg_pool3d}[len(k)]
        if attrs.get("count_include_pad", 0) or not any(pads):
            x = _pool_padding(x, pads, 0.0)
            return pool(
                x, k, stride=attrs.get("strides", 1), ceil_mode=bool(attrs.get("ceil_mode", 0))
            )
        if pads[: len(k)] != pads[len(k) :]:
            raise NotImplementedError("OnnxNetwork: AveragePool with asymmetric pads")
        return pool(
            x,
            k,
            stride=attrs.get("strides", 1),
            padding=pads[: len(k)],
            ceil_mode=bool(attrs.get("ceil_mode", 0)),
            count_include_pad=False,
        )

    def _op_GlobalAveragePool(self, a, _):
        return a[0].mean(dim=tuple(range(2, a[0].dim())), keepdim=True)

    def _op_Pad(self, a, attrs):
        pads = [
            int(p) for p in (a[1].tolist() if len(a) > 1 and a[1] is not None else attrs["pads"])
        ]
        value = float(a[2]) if len(a) > 2 and a[2] is not None else attrs.get("value", 0.0)
        k = len(pads) // 2
        if any(pads[:2]) or any(pads[k : k + 2]):
            raise NotImplementedError("OnnxNetwork: Pad of the batch or channel axis")
        return _pool_padding(a[0], pads[2:k] + pads[k + 2 :], value)

    # shapes ---------------------------------------------------------------------------------------
    def _op_Flatten(self, a, attrs):
        axis = attrs.get("axis", 1)
        return a[0].reshape(math.prod(a[0].shape[:axis]), -1)

    def _op_Reshape(self, a, _):
        shape = [a[0].shape[i] if t == 0 else int(t) for i, t in enumerate(a[1].tolist())]
        return a[0].reshape(shape)

    def _op_Transpose(self, a, attrs):
        return a[0].permute(*attrs.get("perm", reversed(range(a[0].dim()))))

    def _op_Squeeze(self, a, attrs):
        axes = a[1].tolist() if len(a) > 1 and a[1] is not None else attrs.get("axes")
        if axes is None:
            return a[0].squeeze()
        return a[0].squeeze(tuple(ax % a[0].dim() for ax in axes))

    def _op_Unsqueeze(self, a, attrs):
        axes = a[1].tolist() if len(a) > 1 and a[1] is not None else attrs["axes"]
        x = a[0]
        for ax in sorted(ax % (x.dim() + len(axes)) for ax in axes):
            x = x.unsqueeze(ax)
        return x

    def _op_Concat(self, a, attrs):
        return torch.cat(a, dim=attrs["axis"])

    def _op_ConstantOfShape(self, a, attrs):
        # a tensor of the shape a[0], filled with the value's one entry (default: float 0)
        from onnx import numpy_helper

        value = attrs.get("value")
        fill = numpy_helper.to_array(value).reshape(-1)[0] if value is not None else np.float32(0)
        return self._tensor(np.full([int(d) for d in a[0].tolist()], fill))

    def _op_Shape(self, a, _):
        return torch.tensor(list(a[0].shape), dtype=torch.int64, device=self.device)

    def _op_Gather(self, a, attrs):
        # (a scalar index drops the axis: the shape as a tuple, which may be empty; a negative
        # index counts from the end)
        axis = attrs.get("axis", 0) % a[0].dim()
        index = a[1].reshape(-1) % a[0].shape[axis]
        return torch.index_select(a[0], axis, index).reshape(
            (*a[0].shape[:axis], *a[1].shape, *a[0].shape[axis + 1 :])
        )

    def _op_Slice(self, a, attrs):
        # the bounds from the inputs (opset 10), else from the attributes (opset 1)
        if len(a) > 2:
            starts, ends = a[1].tolist(), a[2].tolist()
            axes = a[3].tolist() if len(a) > 3 and a[3] is not None else None
            steps = a[4].tolist() if len(a) > 4 and a[4] is not None else [1] * len(starts)
        else:
            starts, ends = list(attrs["starts"]), list(attrs["ends"])
            axes, steps = attrs.get("axes"), [1] * len(starts)
        axes = list(range(len(starts))) if axes is None else list(axes)
        index = [slice(None)] * a[0].dim()
        for s, e, ax, st in zip(starts, ends, axes, steps, strict=True):
            index[ax] = slice(s, min(e, a[0].shape[ax]), st)
        return a[0][tuple(index)]

    # NOLINTEND(naming)

    # lowering to cora.nn.NeuralNetwork ------------------------------------------------------------
    def _lower(self, max_elements):
        """The steps of the chain, its dense layers (W, b) and the activations' names in order, in
        float64 on the CPU."""
        net = self.cast(torch.float64, "cpu")
        steps, maps = [], 0
        # each value: its tag (index of the chain input it is affine in, None for a constant),
        # its images of the unit vectors of that input (homogeneous) and of zero (the bias row)
        n = self.num_inputs
        if n * n > max_elements:
            raise _NotAChain(f"an input of {n} dimensions exceeds max_elements")
        basis = torch.eye(n, dtype=torch.float64)
        values = {k: (None, v, v) for k, v in net.constants.items()}
        values[self.input_name] = (
            0,
            basis.reshape(n, *self.input_shape),
            torch.zeros(1, *self.input_shape, dtype=torch.float64),
        )
        tag_size = {0: n}
        for op, ins, outs, attrs in net.nodes:
            args = [values[name] if name else (None, None, None) for name in ins]
            tags = {t for t, _, _ in args if t is not None}
            if len(tags) > 1:
                raise _NotAChain(f"{op} joins two layers (a residual connection)")
            tag = tags.pop() if tags else None
            if tag is None or (op in STRUCTURE_OPS and not _moves_data(op, args[0][0] is not None)):
                out = net._run(op, [v for _, v, _ in args], attrs)
                values[outs[0]] = (None, out, out)
                continue
            if op in ACTIVATIONS:
                # the affine map from the chain input `tag` to here is one layer
                _, lin, zero = args[0]
                layer = (lin.reshape(tag_size[tag], -1).T.contiguous(), zero.reshape(-1).clone())
                steps += [layer, ACTIVATIONS[op]]
                maps += 1
                size = layer[0].shape[0]
                if size * size > max_elements:  # the unit vectors of the next layer
                    raise _NotAChain(f"a layer of {size} neurons exceeds max_elements")
                tag_size[maps] = size
                eye = torch.eye(size, dtype=torch.float64).reshape(size, *lin.shape[1:])
                values[outs[0]] = (maps, eye, torch.zeros_like(eye[:1]))
                continue
            if op not in LINEAR_OPS | DATA_MOVES:
                raise _NotAChain(f"{op} is neither affine nor relu/sigmoid/tanh")
            values[outs[0]] = (tag, *net._lower_affine(op, args, attrs))
            if values[outs[0]][1].numel() > max_elements:
                raise _NotAChain(f"{op}: the image of the unit vectors exceeds max_elements")
        # the last affine part: the output layer, without activation
        tag, lin, zero = values[self.output_name]
        if tag is None:
            raise _NotAChain("the output does not depend on the input")
        steps.append((lin.reshape(tag_size[tag], -1).T.contiguous(), zero.reshape(-1).clone()))
        steps, self.merged_relu_pairs = _merge_relu_pairs(steps)
        return steps

    def _lower_affine(self, op, args, attrs):
        """An affine node on (images of the unit vectors, image of zero): the first without the
        additive constants (so the matrix is exact), the second as it is."""
        tagged = [t is not None for t, _, _ in args]
        lin_args = [v for _, v, _ in args]
        if op in ("Mul", "MatMul", "Gemm") and sum(tagged[:2]) > 1:
            raise _NotAChain(f"{op} of two values that depend on the input")
        if op == "Div" and tagged[1]:
            raise _NotAChain("Div by a value that depends on the input")
        zero = self._run_batched(op, [z for _, _, z in args], tagged, attrs)
        if op in ("Add", "Sub"):
            # the constant drops out; Sub(const, x) is -x
            parts = [v if t else None for v, t in zip(lin_args, tagged, strict=True)]
            if op == "Sub" and parts[1] is not None:
                parts[1] = -parts[1]
            lin = sum(p for p in parts if p is not None)
            return lin.expand(lin.shape[0], *zero.shape[1:]), zero
        if op in ("Gemm", "Conv"):
            return self._run_batched(op, lin_args[:2], tagged[:2], attrs), zero
        if op == "BatchNormalization":
            x, scale, bias, mean, var = lin_args[:5]
            homogeneous = [x, scale, torch.zeros_like(bias), torch.zeros_like(mean), var]
            return self._run_batched(op, homogeneous, tagged[:5], attrs), zero
        if op == "Concat":
            # a constant part of the concatenation is zero on the unit vectors
            parts = [v if t else torch.zeros_like(v) for v, t in zip(lin_args, tagged, strict=True)]
            return self._run_batched(op, parts, tagged, attrs), zero
        if op == "Pad":
            return self._run_batched(
                op, lin_args[:2] + [None], tagged[:2] + [False], {**attrs, "value": 0.0}
            ), zero
        return self._run_batched(op, lin_args, tagged, attrs), zero

    # ------------------------------------------------------------------- lowering with convolutions
    def _lower_structured(self):
        """The layers of a graph with convolutions, one per linear node, none made a matrix: a Conv
        (a BatchNormalization after it folded in, else as a depthwise one, as an AveragePool) a
        conv2d layer, a Gemm or MatMul a dense one, a data move (Transpose, Pad, Slice, Concat with
        constants) a gather, found by running the node on the indices; Flatten and Reshape change
        only the shape. A value is a pending sum of maps of earlier layers' outputs (_Expr): an
        activation or the output makes it layers, the longest term as a chain and each other term
        as a residual of the last one (an Add of two branches, as in a ResNet)."""
        net = self.cast(torch.float64, "cpu")
        steps, placed = [], []  # the steps; placed[k]: the step of the linear layer k
        values = dict(net.constants)
        given = tuple(self.input_shape)
        unbatched = len(given) < 2 or given[0] != 1  # no batch axis (nn4sys' [12, 8])
        chain = {self.input_name: _Expr((1, *given) if unbatched else given, [(-1, [])])}
        chain[self.input_name].unbatched = unbatched
        done = {}  # id of an expression made layers -> the layer of its value


        def emit(maps, source, residuals=()):
            # the maps as layers, the first reading source, the last adding the residuals
            for k, layer in enumerate(maps):
                graph = {"source": source}
                if k == len(maps) - 1 and residuals:
                    graph["residuals"] = [{"source": j, "map": m} for j, m in residuals]
                placed.append(len(steps))
                steps.append(_with_graph(layer, graph))
                source = len(placed) - 1
            return source

        def activated(k):
            # whether the linear layer k has its activation already
            return placed[k] + 1 < len(steps) and isinstance(steps[placed[k] + 1], str)

        def give(k, activation):
            # the activation of the linear layer k, the step right after it
            steps.insert(placed[k] + 1, activation)
            placed[k + 1:] = [a + 1 for a in placed[k + 1:]]

        def materialize(expr):
            # the expression as layers (once); a bare output of a layer (or the input) stays itself
            if len(expr.terms) == 1 and not expr.terms[0][1] and expr.bias is None:
                return expr.terms[0][0]
            if id(expr) in done:
                return done[id(expr)][0]
            size = math.prod(expr.shape[1:])
            terms = sorted(expr.terms, key=lambda t: -len(t[1]))
            (src, maps), others = terms[0], terms[1:]
            residuals = []
            for j, m in others:
                # a longer branch: its first maps as layers, the last as the residual's map
                if len(m) > 1:
                    j = emit(m[:-1], j)
                residuals.append((j, m[-1] if m else None))
            maps = list(maps) or [_gather(list(range(size)), size, torch.zeros(size))]
            if expr.bias is not None:
                maps[-1] = _add_bias(maps[-1], expr.bias)
            done[id(expr)] = (emit(maps, src, residuals), expr)  # (the expression kept alive)
            return done[id(expr)][0]

        def terms(expr):
            # the terms of an expression, one term if it is made layers already
            if id(expr) in done:
                return [(done[id(expr)][0], [])], None
            return expr.terms, expr.bias

        def single(expr):
            # one term without a pending constant, for a map after it
            if len(expr.terms) > 1 or id(expr) in done:
                return _Expr(expr.shape, [(materialize(expr), [])])
            src, maps = expr.terms[0]
            if expr.bias is None:
                return expr
            size = math.prod(expr.shape[1:])
            maps = list(maps) or [_gather(list(range(size)), size, torch.zeros(size))]
            maps[-1] = _add_bias(maps[-1], expr.bias)
            return _Expr(expr.shape, [(src, maps)])

        def activate(expr, activation):
            # the expression as a layer with the activation (a fresh layer: no other reader)
            before = len(placed)
            k = materialize(expr)
            if k < 0 or k < before or activated(k):
                size = math.prod(expr.shape[1:])
                k = emit([_gather(list(range(size)), size, torch.zeros(size))], k)
            else:
                done.pop(id(expr), None)
            give(k, activation)
            return k

        def products(a, b, ia, ib, out_shape):
            # the sums over t of a[ia[t, o]] b[ib[t, o]] (index lists (K, O)): the factors [a; b]
            # of every product by two gathers, a product layer ([a o b; 0]), then its first half
            # summed over t by a 1 x 1 convolution
            K, O = ia.shape
            ka, kb = materialize(single(a)), materialize(single(b))
            na, nb = math.prod(a.shape[1:]), math.prod(b.shape[1:])
            none = torch.full((K * O,), -1, dtype=torch.int64)
            ga = _gather(torch.cat([ia.reshape(-1), none]).tolist(), na, torch.zeros(2 * K * O))
            gb = _gather(torch.cat([none, ib.reshape(-1)]).tolist(), nb, torch.zeros(2 * K * O))
            k = activate(_Expr((1, 2 * K * O), [(ka, [ga]), (kb, [gb])]), "product")
            w = torch.cat([torch.ones(K), torch.zeros(K)]).to(torch.float64).reshape(1, 2 * K, 1, 1)
            total = _conv(w, torch.zeros(1), (1, 2 * K, O, 1), {}, (1, 1, O, 1))
            return _Expr(out_shape, [(k, [total])])

        def softmax(expr, axis):
            # 1 / sum_t exp(x_t - x_q) along the axis: the differences by two gathers (one times
            # -1), exp, their sums by a 1 x 1 convolution, then 1 / max(s, 1) (s >= 1: t = q)
            shape = expr.shape
            n, M = math.prod(shape[1:]), shape[axis]
            idx = torch.arange(n).reshape(shape[1:])
            moved = idx.movedim(axis - 1, -1)  # (..., M): the entries along the axis
            # it[t, q]: the entry t of q's row; iq[t, q] = q
            rows = moved.unsqueeze(-2).expand(*moved.shape, M)  # (..., q, t)
            it = torch.empty(M, n, dtype=torch.int64)
            it[:, moved.reshape(-1)] = rows.reshape(-1, M).T
            iq = torch.arange(n).expand(M, n)
            kx = materialize(single(expr))
            zero = torch.zeros(M * n)
            minus = torch.full((M * n,), -1.0, dtype=torch.float64)
            dt = _gather(it.reshape(-1).tolist(), n, zero)
            dq = _gather(iq.reshape(-1).tolist(), n, zero, minus)
            ke = activate(_Expr((1, M * n), [(kx, [dt]), (kx, [dq])]), "exp")
            w = torch.ones(1, M, 1, 1, dtype=torch.float64)
            total = _conv(w, torch.zeros(1), (1, M, n, 1), {}, (1, 1, n, 1))
            return _Expr(shape, [(activate(_Expr((1, n), [(ke, [total])]), "reciprocal"), [])])

        def max_pool(expr, shape, out_shape, attrs):
            # max(a, b) = b + relu(a - b): the window's items in pairs, round by round; a round is
            # the differences (a grouped convolution) and their ReLU, then a gather of the ReLUs
            # plus the second item of each pair (and an odd last one) as a residual convolution
            c, (kh, kw) = shape[1], attrs["kernel_shape"]
            ho, wo = out_shape[2], out_shape[3]
            pixels = ho * wo
            src, items, first = materialize(single(expr)), kh * kw, True

            def conv(rows, n_in, from_shape, spec):
                # a grouped convolution: row j of `rows` (out, n_in) per channel
                m = torch.as_tensor(rows, dtype=torch.float64)
                k = m.reshape(-1, 1, kh, kw) if first else m.reshape(-1, n_in, 1, 1)
                k = k.repeat(c, 1, 1, 1)
                out = (1, c * m.shape[0], ho, wo)
                return _conv(k, torch.zeros(k.shape[0]), from_shape, spec, out)

            while items > 1 or first:
                pairs, left = items // 2, items % 2
                spec = (
                    {**{a: attrs[a] for a in ("strides", "dilations") if a in attrs}, "group": c}
                    if first
                    else {"group": c}
                )
                from_shape = shape if first else (1, c * items, ho, wo)
                if pairs == 0:  # a 1 x 1 window: the selection only
                    return emit([conv(np.eye(1), items, from_shape, spec)], src)
                diff, pick = np.zeros((pairs, items)), np.zeros((pairs + left, items))
                for j in range(pairs):
                    diff[j, 2 * j], diff[j, 2 * j + 1] = 1.0, -1.0
                    pick[j, 2 * j + 1] = 1.0
                if left:
                    pick[pairs, items - 1] = 1.0
                relu = emit([conv(diff, items, from_shape, spec)], src)
                give(relu, "relu")
                # the ReLU of pair j at item j of each channel, 0 at an odd last item
                index = [
                    ((ch * pairs + j) * pixels + p) if j < pairs else -1
                    for ch in range(c)
                    for j in range(pairs + left)
                    for p in range(pixels)
                ]
                size = c * (pairs + left) * pixels
                gather = _gather(index, c * pairs * pixels, torch.zeros(size))
                src = emit([gather], relu, [(src, conv(pick, items, from_shape, spec))])
                items, first = pairs + left, False
            return src

        for op, ins, outs, attrs in net.nodes:
            linked = [name for name in ins if name in chain]
            if not linked:
                values[outs[0]] = net._run(op, [values.get(n) if n else None for n in ins], attrs)
                continue
            if any(getattr(chain[n], "unbatched", False) for n in linked):
                # a value without a batch axis (nn4sys' [12, 8], cctsdb's flat image and patch,
                # several inputs joined): a Reshape to a batch of 1 reads it, a Slice or a Gather
                # of constant indices moves its entries (a gather), it stays without a batch axis
                expr = chain[ins[0]] if ins[0] in chain else None
                if (op not in ("Reshape", "Slice", "Gather") or expr is None
                        or not getattr(expr, "unbatched", False)
                        or any(n in chain for n in ins[1:])):
                    raise _NotAChain(
                        f"{op} of an input without a batch axis (only a Reshape, Slice or Gather)")
                shape = expr.shape[1:]  # the value's own shape (expr.shape: a batch of 1 first)
                size = math.prod(shape)
                if op == "Reshape":
                    probe = torch.zeros(shape, dtype=torch.float64)
                    out_shape = tuple(net._run(op, [probe, values[ins[1]]], attrs).shape)
                    batched = len(out_shape) >= 2 and out_shape[0] == 1
                    reshaped = _Expr(out_shape if batched else (1, *out_shape), expr.terms,
                                     expr.bias)
                    reshaped.unbatched = not batched
                    chain[outs[0]] = reshaped
                    continue
                # the input index + 1 of each output entry, and the moved constant
                idx = torch.arange(1, size + 1, dtype=torch.float64).reshape(shape)
                moved = net._run(op, [idx] + [values.get(n) if n else None for n in ins[1:]],
                                 attrs)
                index = (moved.reshape(-1).round().long() - 1).tolist()
                src, maps = single(expr).terms[0]
                gathered = _Expr((1, *moved.shape),
                                 [(src, maps + [_gather(index, size, torch.zeros(len(index)))])])
                gathered.unbatched = True
                chain[outs[0]] = gathered
                continue
            if any(getattr(chain[n], "column", False) for n in linked) and (
                len(set(linked)) > 1 or op in STRUCTURE_OPS
            ):
                raise _NotAChain(f"{op} of a column (the batch axis transposed) and more")
            if op in STRUCTURE_OPS and not _moves_data(op, ins[0] in chain):
                # shape arithmetic on the chain: its shape only
                probes = [
                    torch.zeros(1, *chain[n].shape[1:], dtype=torch.float64)
                    if n in chain
                    else values.get(n)
                    if n
                    else None
                    for n in ins
                ]
                values[outs[0]] = net._run(op, probes, attrs)
                continue
            if op == "Concat" and len(set(linked)) > 1:
                # branches side by side: each term padded into its place, the constants as bias
                shapes = [chain[n].shape if n in chain else tuple(values[n].shape) for n in ins]

                def probes(i, part, shapes=shapes):
                    # zeros of every part's shape, `part` at the i-th
                    zs = [torch.zeros(1, *sh[1:], dtype=torch.float64) for sh in shapes]
                    zs[i] = part
                    return zs

                pieces, bias = [], None
                for i, n in enumerate(ins):
                    if n not in chain:
                        moved = net._run(op, probes(i, values[n].to(torch.float64)), attrs)
                        bias = moved.reshape(-1) if bias is None else bias + moved.reshape(-1)
                        continue
                    # the place of each entry of this part in the output (-1: another part's)
                    size_i = math.prod(shapes[i][1:])
                    idx = torch.arange(1, size_i + 1, dtype=torch.float64)
                    idx = idx.reshape(1, *shapes[i][1:])
                    index = (net._run(op, probes(i, idx), attrs).reshape(-1).round().long() - 1)
                    place = _gather(index.tolist(), size_i, torch.zeros(len(index)))
                    t, b = terms(chain[n])
                    pieces += [(src, list(maps) + [place]) for src, maps in t]
                    if b is not None:
                        moved = torch.cat([b.to(torch.float64), torch.zeros(1)])[index]
                        bias = moved if bias is None else bias + moved
                out_shape = tuple(net._run(op, probes(0, torch.zeros(1, *shapes[0][1:],
                                                                     dtype=torch.float64)),
                                           attrs).shape)
                chain[outs[0]] = _Expr(out_shape, pieces, bias)
                continue
            if op in ("Add", "Sub") and len(ins) == 2 and len(set(linked)) == 2:
                # two branches: the sum of their terms (a difference: b's through -I)
                a, b = chain[ins[0]], chain[ins[1]]
                if a.shape != b.shape:
                    raise _NotAChain(f"{op} of two branches of other shapes")
                (ta, ba), (tb, bb) = terms(a), terms(b)
                if op == "Sub":
                    tb, bb = _scaled_terms(tb, bb, -torch.eye(math.prod(b.shape[1:]),
                                                              dtype=torch.float64))
                bias = ba if bb is None else bb if ba is None else ba + bb
                chain[outs[0]] = _Expr(a.shape, ta + tb, bias)
                continue
            if op == "MatMul" and len(ins) == 2 and len(linked) == 2:
                # a product of two values (attention): A (..., n, K) times B (..., K, m)
                a, b = chain[ins[0]], chain[ins[1]]
                ia = torch.arange(math.prod(a.shape)).reshape(a.shape).unsqueeze(-1)
                ib = torch.arange(math.prod(b.shape)).reshape(b.shape).unsqueeze(-3)
                ia, ib = torch.broadcast_tensors(ia, ib)  # (..., n, K, m)
                out_shape = tuple(ia.shape[:-2]) + (ia.shape[-1],)
                if out_shape[0] != 1:
                    raise _NotAChain("MatMul of two values with a batch of other sizes")
                K = ia.shape[-2]
                chain[outs[0]] = products(
                    a, b, ia.movedim(-2, 0).reshape(K, -1), ib.movedim(-2, 0).reshape(K, -1),
                    out_shape,
                )
                continue
            if op == "Softmax" and len(linked) == 1:
                # a softmax inside the network (the output's may be dropped, layers())
                expr = chain[ins[0]]
                axis = attrs.get("axis", -1 if net.opset >= 13 else 1) % len(expr.shape)
                if net.opset < 13 and axis != len(expr.shape) - 1:
                    raise _NotAChain("Softmax before opset 13 over more than the last axis")
                if axis == 0:
                    raise _NotAChain("Softmax over the batch axis")
                chain[outs[0]] = softmax(expr, axis)
                continue
            if op == "Div" and len(ins) == 2 and len(set(linked)) == 2:
                # a quotient of two values: a times 1 / b (b > 0 in verify, nn4sys' x^3 / sum x^3),
                # b broadcast to a's entries (a product layer of gathers)
                a, b = chain[ins[0]], chain[ins[1]]
                inverse = _Expr(b.shape, [(activate(b, "inverse"), [])])
                ia = torch.arange(math.prod(a.shape)).reshape(a.shape)
                ib = torch.arange(math.prod(b.shape)).reshape(b.shape)
                ia, ib = torch.broadcast_tensors(ia, ib)
                if tuple(ia.shape) != tuple(a.shape):
                    raise _NotAChain("Div of two values that broadcasts the dividend")
                chain[outs[0]] = products(a, inverse, ia.reshape(1, -1), ib.reshape(1, -1),
                                          tuple(a.shape))
                continue
            if op == "Mul" and len(ins) == 2 and len(linked) == 2:
                # a product of two values: a product layer of [a; b] ([a o b; 0]), its first half
                a, b = chain[ins[0]], chain[ins[1]]
                if a.shape != b.shape:
                    raise _NotAChain("Mul of two values of other shapes")
                n = math.prod(a.shape[1:])
                if n > MAX_PRODUCT:
                    raise _NotAChain(f"Mul of two values of {n} entries exceeds {MAX_PRODUCT}")
                eye = torch.eye(n, dtype=torch.float64)
                zero_n = torch.zeros(n, n, dtype=torch.float64)
                (ta, ba), (tb, bb) = terms(a), terms(b)
                ta, ba = _scaled_terms(ta, ba, torch.cat([eye, zero_n]))
                tb, bb = _scaled_terms(tb, bb, torch.cat([zero_n, eye]))
                bias = ba if bb is None else bb if ba is None else ba + bb
                k = activate(_Expr((1, 2 * n), ta + tb, bias), "product")
                first = torch.cat([torch.eye(n), torch.zeros(n, n)], 1).to(torch.float64)
                zero = torch.zeros(n, dtype=torch.float64)
                chain[outs[0]] = _Expr(a.shape, [(k, [(first, zero)])])
                continue
            if len(set(linked)) > 1 or len(linked) > 1:
                raise _NotAChain(f"{op} joins two branches")
            x_name = linked[0]
            expr = chain[x_name]
            shape = expr.shape
            column = getattr(expr, "column", False)
            if op == "Transpose" and len(shape) == 2 and (column or shape[0] == 1):
                # a row (1, n) as a column (n, 1), or back: the same entries, a flag (ml4acopf)
                flipped = _Expr(shape, expr.terms, expr.bias)
                flipped.column = not column
                chain[outs[0]] = flipped
                continue
            if column:
                # a column takes only a constant matrix from the left: C (m, n) x as a dense layer
                if op != "MatMul" or ins[1] != x_name or ins[0] not in values:
                    raise _NotAChain(f"{op} of a column (the batch axis transposed)")
                C = values[ins[0]].to(torch.float64)
                src, maps = single(expr).terms[0]
                zero = torch.zeros(C.shape[0], dtype=torch.float64)
                product = _Expr((1, C.shape[0]), [(src, maps + [(C.contiguous(), zero)])])
                product.column = True
                chain[outs[0]] = product
                continue
            probe = torch.zeros(1, *shape[1:], dtype=torch.float64)
            args = [probe if n == x_name else (values.get(n) if n else None) for n in ins]
            out_shape = tuple(net._run(op, args, attrs).shape)
            size = math.prod(shape[1:])

            def then(layer, expr=expr, out_shape=out_shape):
                # the map after the expression
                src, maps = single(expr).terms[0]
                return _Expr(out_shape, [(src, maps + [layer])])

            if op == "LeakyRelu":
                # leaky_relu(x) = relu((1 - a) x) + a x for 0 <= a <= 1, exactly: a ReLU layer of
                # the scaled value and a residual a x, so every bounding of the ReLU (its
                # relaxations, its splits) bounds the LeakyRelu, as tight as its own line would
                alpha = float(attrs.get("alpha", 0.01))
                if not 0.0 <= alpha <= 1.0:
                    raise _NotAChain(f"LeakyRelu of a slope {alpha} outside [0, 1]")
                kx = materialize(expr)
                relu = emit([_gather(list(range(size)), size, torch.zeros(size),
                                     torch.full((size,), 1.0 - alpha, dtype=torch.float64))], kx)
                give(relu, "relu")
                chain[outs[0]] = _Expr(out_shape, [
                    (relu, []),
                    (kx, [_gather(list(range(size)), size, torch.zeros(size),
                                  torch.full((size,), alpha, dtype=torch.float64))]),
                ])
                continue
            if op in ACTIVATIONS:
                # in place only on a layer made just now (nothing else reads it yet)
                before = len(placed)
                k = materialize(expr)
                if k < 0 or k < before or activated(k):
                    # (a layer's output that others may read keeps its own)
                    k = emit([_gather(list(range(size)), size, torch.zeros(size))], k)
                else:
                    done.pop(id(expr), None)  # the layer's own output is now the activation's
                give(k, ACTIVATIONS[op])
                chain[outs[0]] = _Expr(out_shape, [(k, [])])
                continue
            if op == "Conv":
                w = args[1]
                if w.dim() == 3:  # Conv1D as a 2-D convolution of width 1
                    w = w.unsqueeze(-1)
                b = args[2] if len(args) > 2 and args[2] is not None else torch.zeros(w.shape[0])
                chain[outs[0]] = then(_conv(w, b, shape, attrs, out_shape))
            elif op == "ConvTranspose" and len(shape) == 4:
                # the transpose of the convolution from the output back to the input
                w = args[1]
                cout = out_shape[1]
                b = args[2] if len(args) > 2 and args[2] is not None else torch.zeros(cout)
                spec = _conv(w, torch.zeros(w.shape[0]), out_shape, attrs, shape)
                spec["bias"] = torch.broadcast_to(b.reshape(-1, 1, 1), out_shape[1:]).reshape(-1)
                spec["bias"] = spec["bias"].to(torch.float64).contiguous()
                spec["conv_transpose2d"] = spec.pop("conv2d")
                spec["output"] = spec.pop("input")
                chain[outs[0]] = then(spec)
            elif op == "BatchNormalization":
                scale, shift, mean, var = args[1:5]
                factor = scale / torch.sqrt(var + attrs.get("epsilon", 1e-5))
                c, offset = shape[1], shift - mean * factor
                fused = _fold_batch_norm(single(expr), factor, offset)
                if fused is None and len(shape) == 2:
                    # of features (after a Gemm): a diagonal dense layer
                    fused = then((torch.diag(factor).contiguous(), offset.contiguous()))
                if fused is None and len(shape) == 3:
                    # of a sequence (C, L) (a transformer's tokens): a gather with factors
                    per = [1, c, 1]
                    f = torch.broadcast_to(factor.reshape(per), (1, *shape[1:])).reshape(-1)
                    o = torch.broadcast_to(offset.reshape(per), (1, *shape[1:])).reshape(-1)
                    fused = then(_gather(list(range(size)), size, o.contiguous(), f.contiguous()))
                chain[outs[0]] = fused or then(
                    _conv(factor.reshape(c, 1, 1, 1), offset, shape, {"group": c}, out_shape)
                )
            elif (
                op == "AveragePool"
                and not attrs.get("ceil_mode", 0)
                and (attrs.get("count_include_pad", 0) or not any(attrs.get("pads", [])))
            ):
                k, c = list(attrs["kernel_shape"]), shape[1]
                w = torch.full((c, 1, *k), 1.0 / math.prod(k), dtype=torch.float64)
                chain[outs[0]] = then(_conv(w, torch.zeros(c), shape, {**attrs, "group": c},
                                            out_shape))
            elif op in ("Mul", "Div", "Neg", "Cast"):
                # an element-wise scaling by constants: folded into the map before, else a layer
                if op == "Div" and ins[0] != x_name:
                    raise _NotAChain("Div by a value that depends on the input")
                at = ins.index(x_name)
                full = lambda v, at=at, args=args: [  # noqa: E731
                    v if i == at else a for i, a in enumerate(args)
                ]
                factor = net._run(op, full(torch.ones_like(probe)), attrs)
                if tuple(factor.shape) != tuple(probe.shape):
                    raise _NotAChain(f"{op} broadcasts the value to another shape")
                chain[outs[0]] = _scale(expr, single, then, factor.reshape(-1), shape, out_shape)
            elif op in ("ReduceSum", "ReduceMean"):
                # a sum or a mean over axes (the batch axis of one row dropped): the matrix of
                # ones, or of 1 / count
                axes = args[1] if len(args) > 1 and args[1] is not None else attrs.get("axes", [])
                axes = [int(a) % len(shape) for a in axes] or list(range(1, len(shape)))
                dims = tuple(a for a in axes if a)
                keep = bool(attrs.get("keepdims", 1))
                rows = math.prod(out_shape[1:])
                mean = op == "ReduceMean"
                lin = _chunked_images(
                    lambda unit, dims=dims, keep=keep, mean=mean: (
                        unit.mean(dim=dims, keepdim=keep) if mean else
                        unit.sum(dim=dims, keepdim=keep)
                    )
                    if dims
                    else unit,
                    size, shape, rows,
                )
                chain[outs[0]] = then((lin, torch.zeros(rows, dtype=torch.float64)))
            elif op in ("Gemm", "MatMul"):
                if ins[0] != x_name:
                    raise _NotAChain(f"{op} of a constant times the value")
                # the matrix: the images of the unit vectors, a chunk at a time (after a wide
                # convolution, as malbeware's 61504 entries, the identity alone is 30 GB)
                zero = torch.zeros(1, *shape[1:], dtype=torch.float64)
                bias = net._run(op, [zero] + args[1:], attrs)
                # a row times a constant matrix: its weights (vggnet16's 25088 x 4096 at once)
                lin = _constant_matrix(op, args, attrs, shape)
                rows = _row_matmul(op, args, shape)
                if lin is None and rows is not None and size * bias.numel() > ROW_MATMUL_ENTRIES:
                    # the rows of a value (1, K, d) times B (d, m), whose matrix would be K copies
                    # of B on its diagonal (mscn_2048d's sets: 12288 x 12288 per layer): the rows
                    # as the pixels of a (d, K, 1) image (a gather), a 1 x 1 convolution, back
                    src, maps = single(expr).terms[0]
                    chain[outs[0]] = _Expr(out_shape, [(src, maps + rows(bias.reshape(-1)))])
                    continue
                if lin is None:
                    lin = _chunked_images(
                        lambda unit, op=op, args=args, attrs=attrs: net._run_batched(
                            op, [unit] + args[1:2], [True, False], attrs
                        ),
                        size, shape, bias.numel(),
                    )
                chain[outs[0]] = then((lin, bias.reshape(-1)))
            elif op in ("Add", "Sub") and len(ins) == 2:
                other = args[1] if ins[0] == x_name else args[0]
                if math.prod(out_shape[1:]) != size:
                    # the constant broadcasts the value to more entries (ml4acopf's x - t_k for
                    # every threshold): the value repeated by a gather first
                    index = torch.broadcast_to(torch.arange(size).reshape(shape), out_shape)
                    expr = then(_gather(index.reshape(-1).tolist(), size,
                                        torch.zeros(index.numel())))
                    shape, size = out_shape, index.numel()
                if op == "Sub" and ins[1] == x_name:
                    # a constant minus the value: the value negated, then the constant added
                    expr = _scale(expr, single, then, -torch.ones(size, dtype=torch.float64),
                                  shape, out_shape)
                    other = -other
                delta = torch.broadcast_to(other * (-1.0 if op == "Sub" else 1.0), out_shape)
                delta = delta.reshape(-1)
                bias = delta if expr.bias is None else expr.bias + delta
                chain[outs[0]] = _Expr(out_shape, expr.terms, bias)
            elif op in ("Flatten", "Reshape", "Squeeze", "Unsqueeze", "Identity", "Dropout"):
                chain[outs[0]] = _Expr(out_shape, expr.terms, expr.bias)
            elif op in ("Transpose", "Pad", "Slice", "Concat", "Upsample", "Resize", "Gather"):
                # the input index + 1 of each output (0: a constant), and the constants
                idx = torch.arange(1, size + 1, dtype=torch.float64).reshape(1, *shape[1:])
                # a Concat's constant parts and a Pad's value are zeros of the moved indices
                moved_args = [idx if n == x_name else values.get(n) if n else None for n in ins]
                if op == "Concat":
                    moved_args = [
                        a if n == x_name else torch.zeros_like(a)
                        for a, n in zip(moved_args, ins, strict=True)
                    ]
                if op == "Pad" and len(moved_args) > 2:
                    moved_args[2] = None
                moved = net._run(op, moved_args, {**attrs, "value": 0.0} if op == "Pad" else attrs)
                const = net._run(op, args, attrs)
                index = (moved.reshape(-1).round().long() - 1).tolist()
                chain[outs[0]] = then(_gather(index, size, const.reshape(-1)))
            elif op == "MaxPool" and len(shape) == 4:
                pads = list(attrs.get("pads", []))
                kernel = list(attrs["kernel_shape"])
                if attrs.get("ceil_mode", 0) or (any(pads) and (
                        any(d != 1 for d in attrs.get("dilations", [1, 1]))
                        or any(p > k - 1 for p, k in zip(pads, kernel + kernel, strict=True)))):
                    raise _NotAChain("MaxPool with ceil_mode, or pads with dilations or wider "
                                     "than the kernel")
                if any(pads):
                    # the pads as copies of the edge (a gather): each window that reaches into a
                    # pad holds the edge entry too (no dilation, pads below the kernel), so its
                    # maximum is the same as over its entries alone (YOLOv5's SPPF)
                    idx = torch.arange(1, size + 1, dtype=torch.float64).reshape(1, *shape[1:])
                    padded = F.pad(idx, [pads[1], pads[3], pads[0], pads[2]], mode="replicate")
                    index = (padded.reshape(-1).round().long() - 1).tolist()
                    shape = tuple(padded.shape)
                    expr = then(_gather(index, size, torch.zeros(len(index))), out_shape=shape)
                    attrs = {**attrs, "pads": [0, 0, 0, 0]}
                chain[outs[0]] = _Expr(out_shape, [(max_pool(expr, shape, out_shape, attrs), [])])
            else:
                raise _NotAChain(f"{op} on the chain is not a layer yet")
        if self.output_name not in chain:
            raise _NotAChain("the output does not depend on the input")
        out = chain[self.output_name]
        if getattr(out, "column", False):
            raise _NotAChain("the output is a column (the batch axis transposed)")
        last = materialize(out)
        if last != len(placed) - 1 or last < 0:
            # the output is an earlier layer's or the input: one more identity layer
            size = math.prod(out.shape[1:])
            emit([_gather(list(range(size)), size, torch.zeros(size))], last)
        return steps

    def _run_batched(self, op, args, batched, attrs):
        """One node on per-sample values: the batched arguments mapped by vmap, the rest as is."""
        index = [i for i, b in enumerate(batched) if b and args[i] is not None]

        def one(*samples):
            full = list(args)
            for i, v in zip(index, samples, strict=True):
                full[i] = v
            return self._run(op, full, attrs)

        return torch.func.vmap(one)(*[args[i] for i in index])


def cora_layers(steps, convert=None):
    """The cora.nn layer objects of the steps (OnnxNetwork.layers), one per step: a pair (W, b) a
    Linear, a dict its class with the graph keys 'source' and 'residuals', a name its activation;
    convert(tensor) moves every tensor first (default: as it is)."""
    convert = convert or (lambda t: t)
    return [_ACTIVATION_CLASSES[step]() if isinstance(step, str) else _layer_of(step, convert)
            for step in steps]


class _NotAChain(Exception):
    """The graph is not a chain of affine maps and element-wise activations."""


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

JOINED_INPUT = "cora/inputs"  # the flat input of a network of several inputs (their entries joined)

MAX_PRODUCT = 4096  # entries of a product of two values at most (its maps are dense)

# entries of the matrix of a MatMul of a value's rows at most (mscn_128d's, at most 768 squared,
# and vit's stay dense): beyond, a 1 x 1 convolution of the rows (mscn_2048d's 4096, 6144 and 12288
# squared, 0.1 to 1.2 GB each; ten groups of cases of the dual network were 45 GB)
ROW_MATMUL_ENTRIES = 2**23

UNIT_VECTOR_CHUNK = 2**22  # entries of unit vectors per batch of a Gemm's or a MatMul's matrix

ACTIVATIONS = {"Relu": "relu", "Sigmoid": "sigmoid", "Tanh": "tanh", "Sign": "sign", "Exp": "exp",
               "Floor": "floor", "Square": "square", "Cube": "cube", "Sin": "sin", "Cos": "cos"}

# the class of each activation's name (cora_layers)
_ACTIVATION_CLASSES = {name: (lambda cls=cls: getattr(_cora_nn(), cls)()) for name, cls in {
    "relu": "ReLU", "sigmoid": "Sigmoid", "tanh": "Tanh", "square": "Square", "sign": "Sign",
    "exp": "Exp", "reciprocal": "Reciprocal", "product": "Product", "floor": "Floor",
    "cube": "Cube", "inverse": "Inverse", "sin": "Sin", "cos": "Cos", "softplus": "Softplus",
    "root": "Root", "inv_sqrt_root": "InvSqrtRoot", "group_sort": "GroupSort"}.items()}

LINEAR_OPS = {
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Neg",
    "MatMul",
    "Gemm",
    "Conv",
    "BatchNormalization",
    "Flatten",
    "Reshape",
    "Transpose",
    "Squeeze",
    "Unsqueeze",
    "Concat",
    "Identity",
    "Dropout",
    "AveragePool",
    "GlobalAveragePool",
    "Pad",
}

STRUCTURED_OPS = {
    "Conv",
    "ConvTranspose",
    "AveragePool",
    "MaxPool",
    "Resize",
}  # lowered layer by layer, never to a matrix

MASK_MOVES = {"Slice", "Gather", "Reshape", "Transpose", "Concat", "Squeeze", "Unsqueeze",
              "Flatten", "Identity", "Dropout", "Pad"}  # fold_fixed_inputs: data moves

MASK_ELEMENTWISE = {"Add", "Sub", "Mul", "Div", "Neg", "Relu", "Sigmoid", "Tanh", "LeakyRelu",
                    "Sign", "Exp", "Cast", "Floor", "Square", "Cube", "Pow", "Sin",
                    "Cos"}  # fold_fixed_inputs: entry by entry

STRUCTURE_OPS = {"Shape", "Gather", "Constant", "Cast", "Slice"}  # shape arithmetic, never data
DATA_MOVES = {"Slice", "Gather", "Cast"}  # ... unless they move a value of the input: then linear


def _layer_of(step, convert):
    """The layer object of a linear step: a pair (W, b), or a dict of a convolution, a gather, an
    affine map or a matrix ('W'), with its graph keys 'source' and 'residuals'."""
    out = _map_of(step, convert)
    if not isinstance(step, dict):
        return out
    if step.get("source") is not None:
        out.source = int(step["source"])
    if "residuals" in step:
        out.residuals = [(int(r["source"]), None if r.get("map") is None else
                          _map_of(r["map"], convert)) for r in step["residuals"]]
    return out


def _map_of(d, convert):
    """The linear map of a step (a pair or a dict) as its class, its tensors converted."""
    nn = _cora_nn()
    if not isinstance(d, dict):
        return nn.Linear(convert(d[0]), convert(d[1]))
    d = {k: convert(v) if torch.is_tensor(v) else v for k, v in d.items()}
    conv = {k: tuple(d[k]) if k != "groups" else int(d[k])
            for k in ("stride", "dilation", "pads", "groups") if k in d}
    if "identity" in d:
        return nn.Identity(int(d["identity"]))
    if "elementwise_affine" in d:
        return nn.ElementwiseAffine(d["elementwise_affine"], d["offset"], int(d["inputs"]))
    if "batch_norm" in d:
        return nn.BatchNorm(d["batch_norm"], d["offset"], d["mean"], d["var"], list(d["input"]),
                            **({"epsilon": float(d["epsilon"])} if "epsilon" in d else {}))
    if "avg_pool2d" in d:
        return nn.AvgPool2d(tuple(d["avg_pool2d"]), list(d["input"]),
                            **{k: tuple(d[k]) for k in ("stride", "pads") if k in d})
    if "lip_constr_linear" in d:
        return nn.LipConstrLinear(d["lip_constr_linear"], d["bias"], float(d.get("lambda", 1.0)))
    if "W" in d:
        return nn.Linear(d["W"], d["bias"])
    if "gather" in d:
        return nn.Gather(list(d["gather"]), int(d["inputs"]), d["bias"], d.get("scale"))
    if "conv_transpose2d" in d:
        return nn.ConvTranspose2d(d["conv_transpose2d"], d["bias"], list(d["output"]), **conv)
    return nn.Conv2d(d["conv2d"], d["bias"], list(d["input"]), **conv)


def _cora_nn():
    """The module cora.nn (imported late: cora imports this module)."""
    import cora

    return cora.nn


def _moves_data(op, on_data):
    """Whether a STRUCTURE_OPS node moves the entries of a value of the input (its first argument
    is one): a Slice, Gather or Cast of data is a linear map, not shape arithmetic."""
    return op in DATA_MOVES and bool(on_data)


def _conv(w, b, shape, attrs, out_shape):
    """The conv2d dict of cora.nn.NeuralNetwork: a kernel (out, in / groups, kh, kw) on the input
    (1, C, H[, W]) with ONNX's attributes; a Conv1D is a 2-D one of width 1."""
    k = len(shape) - 2
    pads = list(attrs.get("pads", [0] * (2 * k)))
    stride = list(attrs.get("strides", [1] * k))
    dilation = list(attrs.get("dilations", [1] * k))
    if k == 1:
        pads, stride, dilation = [pads[0], 0, pads[1], 0], stride + [1], dilation + [1]
    if attrs.get("auto_pad", b"NOTSET") not in (b"NOTSET", "NOTSET"):
        raise _NotAChain("Conv with auto_pad")
    size = math.prod(out_shape[1:])
    bias = torch.broadcast_to(b.reshape(-1, *([1] * k)), out_shape[1:]).reshape(size)
    return {
        "conv2d": w.reshape(w.shape[0], w.shape[1], w.shape[2], -1).contiguous(),
        "bias": bias.to(torch.float64).contiguous(),
        "input": [shape[1], shape[2], shape[3] if k == 2 else 1],
        "stride": stride,
        "dilation": dilation,
        "pads": pads,
        "groups": int(attrs.get("group", 1)),
    }


def _scaled_terms(terms, bias, M):
    """The terms and the constant of an expression through the dense map M (out, n)."""
    zero = torch.zeros(M.shape[0], dtype=torch.float64)
    terms = [(src, list(maps) + [(M.contiguous(), zero)]) for src, maps in terms]
    return terms, (None if bias is None else M @ bias.to(torch.float64))


def _constant_matrix(op, args, attrs, shape):
    """The matrix (out, in) of a row (1, in) times a constant matrix, a Gemm's alpha B' or a
    MatMul's B, transposed: the images of the unit vectors without computing them (bit for bit
    the same: each image is a row of B' times 1 plus zeros); None for another shape or transA."""
    B = args[1]
    if len(shape) != 2 or shape[0] != 1 or B is None or B.dim() != 2:
        return None
    if op == "Gemm":
        if attrs.get("transA", 0):
            return None
        B = B.T if attrs.get("transB", 0) else B
        alpha = attrs.get("alpha", 1.0)
        B = alpha * B if alpha != 1.0 else B
    if not torch.isfinite(B).all():  # 0 * inf of the unit vectors is nan, not the weight
        return None
    return B.to(torch.float64).T.contiguous()


def _row_matmul(op, args, shape):
    """For a MatMul of a value (1, K, d) by a constant B (d, m): a function of the image of zero
    (K m,) to its maps, a gather of the value as the image (d, K, 1) (entry (k, c) to (c, k)), the
    1 x 1 convolution of the kernel B' (m, d, 1, 1), and a gather back to (1, K, m) with the
    image of zero as bias; None for another node or shape."""
    B = args[1] if len(args) > 1 else None
    if (op != "MatMul" or len(shape) != 3 or shape[0] != 1 or B is None or B.dim() != 2
            or B.shape[0] != shape[2] or not bool(torch.isfinite(B).all())):
        return None
    K, d, m = shape[1], shape[2], B.shape[1]

    def maps(bias):
        to_image = torch.arange(K * d).reshape(K, d).T.reshape(-1)
        to_rows = torch.arange(m * K).reshape(m, K).T.reshape(-1)
        kernel = B.to(torch.float64).T.reshape(m, d, 1, 1)
        conv = _conv(kernel, torch.zeros(m, dtype=torch.float64), (1, d, K, 1), {}, (1, m, K, 1))
        return [_gather(to_image.tolist(), K * d, torch.zeros(K * d)), conv,
                _gather(to_rows.tolist(), m * K, bias.to(torch.float64))]

    return maps


def _chunked_images(image, size, shape, rows):
    """The matrix (rows, size) of a linear map from the images of the unit vectors of a value of
    the shape (batch 1 first), a chunk of UNIT_VECTOR_CHUNK entries at a time: image maps a batch
    (count, *shape[1:]) to (count, ...). (One buffer of unit vectors and the matrix allocated
    once: chunks allocated anew fragment the heap, and the peak grows with every chunk.)"""
    chunk = min(size, max(1, UNIT_VECTOR_CHUNK // size))
    eye = torch.zeros(chunk, size, dtype=torch.float64)
    lin = torch.empty(rows, size, dtype=torch.float64)
    for start in range(0, size, chunk):
        count = min(chunk, size - start)
        unit = eye[:count]
        unit.zero_()
        unit[:, start : start + count].fill_diagonal_(1.0)
        lin[:, start : start + count] = image(unit.reshape(count, *shape[1:])).reshape(count, -1).T
    return lin


def _scale(expr, single, then, factor, shape, out_shape):
    """The expression times the factor of each entry: folded into the map before it (a dense
    layer's rows, a convolution's kernel per channel), else a depthwise convolution of an image
    or a diagonal dense layer of at most MAX_PRODUCT entries."""
    zero = torch.zeros(factor.numel(), dtype=torch.float64)
    if len(shape) == 4:
        per = factor.reshape(shape[1], -1)
        if bool((per == per[:, :1]).all()):
            c, f = shape[1], per[:, 0].contiguous()
            fused = _fold_batch_norm(single(expr), f, torch.zeros(c, dtype=torch.float64))
            return fused or then(
                _conv(f.reshape(c, 1, 1, 1), torch.zeros(c), shape, {"group": c}, out_shape)
            )
    fused = _fold_batch_norm(single(expr), factor, zero)
    if fused is not None:
        return fused
    if factor.numel() > MAX_PRODUCT:
        # many entries (mscn_2048d's 12288): a gather with factors, never a dense diagonal
        n = factor.numel()
        return then(_gather(list(range(n)), n, zero, factor.to(torch.float64)))
    return then((torch.diag(factor).contiguous(), zero))


def _merge_relu_pairs(steps):
    """The dense chain with each ReLU layer whose neurons pair up as t and -t, read by the next
    layer through opposite columns c and -c, folded into the next layer, and the number of pairs:
    c relu(t) - c relu(-t) = c t, so the two layers are the affine map W2[:, P] (W1[P] x + b1[P]) +
    b2 of one neuron P of each pair (ReluSplitter's split layers; docs/nn_verification.md). A layer
    with a neuron outside a pair stays."""
    steps, merged, k = list(steps), 0, 0
    while True:
        at = [i for i, step in enumerate(steps) if not isinstance(step, str)]  # the dense layers
        if k + 1 >= len(at):
            return steps, merged
        i, j = at[k], at[k + 1]
        (W1, b1), (W2, b2) = steps[i], steps[j]
        keep = _relu_pairs(W1, b1, W2) if steps[i + 1:j] == ["relu"] else None
        if keep is None:
            k += 1
            continue
        C = W2[:, keep]
        steps[i:j + 1] = [((C @ W1[keep]).contiguous(), C @ b1[keep] + b2)]
        merged += len(keep)
        k = max(k - 1, 0)  # the layer before may pair with the merged one now


def _relu_pairs(W1, b1, W2):
    """One neuron of each pair (r, s) of the ReLU layer (W1, b1) that the next layer W2 reads with
    W1[s] = -W1[r], b1[s] = -b1[r] and W2[:, s] = -W2[:, r], exactly; None unless every neuron is
    in a pair."""
    rows = torch.cat([W1, b1.reshape(-1, 1)], 1)
    if rows.shape[0] % 2 or not bool(torch.isfinite(rows).all() and torch.isfinite(W2).all()):
        return None
    plain = (rows + 0.0).numpy()  # -0.0 as 0.0: the bytes of equal rows are equal
    negated = (-rows + 0.0).numpy()
    unpaired = {}
    for r in range(plain.shape[0]):
        unpaired.setdefault(plain[r].tobytes(), []).append(r)
    keep, used = [], set()
    for r in range(plain.shape[0]):
        if r in used:
            continue
        partners = [s for s in unpaired.get(negated[r].tobytes(), ())
                    if s not in used and s != r and torch.equal(W2[:, s], -W2[:, r])]
        if not partners:
            return None
        used.update((r, partners[0]))
        keep.append(r)
    return keep


def _split_as_slices(op, ins, outs, attrs, constants):
    """A node as the nodes of the graph: a Split of known sizes (its attribute, or a constant
    input) one Slice per output, which the lowering moves like any other; Pow(x, 2) a Square
    and Pow(x, 3) a Cube (the activations x^2, x^3); the rest as it is."""
    if op == "Pow" and len(ins) == 2 and ins[1] in constants:
        exponent = constants[ins[1]]
        powers = {2.0: "Square", 3.0: "Cube"}
        if exponent.numel() == 1 and float(exponent) in powers:
            return [(powers[float(exponent)], ins[:1], outs, {})]
    sizes = attrs.get("split")
    if op == "Split" and sizes is None and len(ins) > 1 and ins[1] in constants:
        sizes = [int(v) for v in constants[ins[1]].tolist()]
    if op != "Split" or sizes is None:
        return [(op, ins, outs, attrs)]
    axis, at, nodes = attrs.get("axis", 0), 0, []
    for name, size in zip(outs, sizes, strict=True):
        nodes.append(("Slice", ins[:1], [name], {"starts": [at], "ends": [at + int(size)],
                                                  "axes": [axis]}))
        at += int(size)
    return nodes


def _per_axis(scale, x, attrs):
    """The shape that broadcasts a quantization's scale (or zero point) over x: a scalar as it
    is, a vector along the axis (default 1)."""
    if scale.dim() == 0 or scale.numel() == 1:
        return scale.shape if scale.dim() == 0 else ()
    axis = attrs.get("axis", 1) % x.dim()
    return [-1 if d == axis else 1 for d in range(x.dim())]


QUANTIZED_RANGES = {"uint8": (0, 255), "int8": (-128, 127), "uint16": (0, 65535),
                    "int16": (-32768, 32767), "int32": (-2**31, 2**31 - 1)}


def _masks(net, op, ins, attrs, values, masks, out):
    """Which entries of a node's outputs read a free input (fold_fixed_inputs): a data move
    moves its argument's mask, an element-wise node joins its arguments' (broadcast), any other
    node makes every output entry free."""
    if op in MASK_MOVES:
        # the node on the masks as numbers (a constant argument: no entry free)
        def as_mask(n):
            if n in masks:
                return masks[n].to(torch.float64)
            v = values.get(n) if n else None
            return torch.zeros_like(v) if op == "Concat" and v is not None else v

        moved = net._run(op, [as_mask(n) if n else None for n in ins], attrs)
        return [m > 0 for m in (moved if isinstance(moved, tuple) else (moved,))]
    if op in MASK_ELEMENTWISE:
        joined = torch.zeros(out[0].shape, dtype=torch.bool)
        for n in ins:
            if n in masks:
                joined = joined | masks[n]
        return [joined]
    return [torch.ones(v.shape, dtype=torch.bool) for v in out]


def _gather(index, inputs, bias, scale=None):
    """The gather dict of cora.nn.NeuralNetwork: output i is input index[i] (negative: 0), times
    scale[i] if given."""
    out = {
        "gather": list(index),
        "inputs": int(inputs),
        "bias": bias.to(torch.float64).contiguous(),
    }
    if scale is not None:
        out["scale"] = scale.to(torch.float64).contiguous()
    return out


class _Expr:
    """A value of the lowering: the sum of terms (source layer, maps after it; -1: the input) and
    a constant (flat, or None), of the shape (batch first)."""

    def __init__(self, shape, terms, bias=None):
        self.shape, self.terms, self.bias = tuple(shape), list(terms), bias


def _with_graph(layer, graph):
    """A layer as a dict with its graph keys (a dense pair as {'W', 'bias'})."""
    if not isinstance(layer, dict):
        layer = {"W": layer[0], "bias": layer[1]}
    return {**layer, **graph}


def _fold_batch_norm(expr, factor, shift):
    """The expression with a per-channel x * factor + shift folded into its last map, a conv2d or
    a dense pair (kernel or matrix rows and bias scaled); None if that map is neither."""
    src, maps = expr.terms[0]
    if maps and isinstance(maps[-1], tuple) and maps[-1][0].shape[0] == factor.numel():
        # a dense layer's rows: W' = diag(factor) W, b' = factor b + shift
        W, b = maps[-1]
        fused = ((W * factor.reshape(-1, 1)).contiguous(), (b * factor + shift).contiguous())
        return _Expr(expr.shape, [(src, maps[:-1] + [fused])])
    if not maps or not isinstance(maps[-1], dict) or "conv2d" not in maps[-1]:
        return None
    conv = maps[-1]
    c = conv["conv2d"].shape[0]
    if factor.numel() != c:
        return None
    kernel = conv["conv2d"] * factor.reshape(c, 1, 1, 1)
    bias = (conv["bias"].reshape(c, -1) * factor.reshape(c, 1) + shift.reshape(c, 1)).reshape(-1)
    fused = {**conv, "conv2d": kernel.contiguous(), "bias": bias.contiguous()}
    return _Expr(expr.shape, [(src, maps[:-1] + [fused])])


def _add_bias(layer, delta):
    """The layer with delta added to its bias."""
    if isinstance(layer, dict):
        return {**layer, "bias": layer["bias"] + delta}
    return (layer[0], layer[1] + delta)


def _load_model(path):
    """The ModelProto of an .onnx or .onnx.gz file; a file of text (a saved download log in place
    of the model) is a ValueError that says so."""
    import onnx
    from google.protobuf.message import DecodeError

    try:
        if str(path).endswith(".gz"):
            with gzip.open(path, "rb") as stream:
                return onnx.load_model_from_string(stream.read())
        return onnx.load(str(path))
    except DecodeError:
        if looks_like_text(path):
            raise ValueError(f"not an ONNX model (looks like text): {path}") from None
        raise


def looks_like_text(path, size=4096):
    """Whether the first bytes of a file (gunzipped) are printable UTF-8 text, which no
    serialized ONNX model is (it starts with binary field tags)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as stream:
        head = stream.read(size)
    try:
        # (incremental: a multi-byte character cut at the end of the head is no error)
        text = codecs.getincrementaldecoder("utf-8")().decode(head, final=False)
    except UnicodeDecodeError:
        return False
    return bool(text) and all(c.isprintable() or c in "\n\r\t" for c in text)


def _attributes(node):
    """The attributes of a node as a dict of Python values."""
    from onnx import helper

    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def _dims(value_info):
    """The dimensions of a graph input or output; a symbolic or unset one is 1."""
    return [d.dim_value if d.dim_value > 0 else 1 for d in value_info.type.tensor_type.shape.dim]


def _pool_padding(x, pads, value):
    """ONNX pads (begin..., end...) applied to the spatial axes of x (N, C, *spatial)."""
    if not pads or not any(pads):
        return x
    k = len(pads) // 2
    flat = []
    for i in reversed(range(k)):  # torch's pad lists the last axis first
        flat += [pads[i], pads[i + k]]
    return F.pad(x, flat, value=value)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
