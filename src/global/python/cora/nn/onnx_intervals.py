"""onnx_intervals - sound interval bounds of an ONNX graph, node by node, in float64

The graph of a cora.nn.onnx_network.OnnxNetwork runs on intervals [lo, hi] of float64 tensors that
enclose the values of the network in real arithmetic (its constants as given) for every input of an
interval. Each node's result is rounded outward: a data move, a selection or a monotone operation
without arithmetic (Reshape, Slice, Gather, Concat, ScatterND, Where, Relu, Max, Min, Clip, MaxPool,
nearest Resize) runs on the lower and on the upper ends and is exact; Add, Sub, Mul, Div and Sqrt
are interval arithmetic, each end moved one float64 step outward (round to nearest errs by half a
step at most); Conv, MatMul and Gemm of constant weights take the center c and radius r of the
interval, W c + b with the error bound gamma_(K+2) (|W| |c| + |b|) of a sum of K products in any
order (the rounding of that bound itself covered), plus |W| r (torch's float64 convolutions and
products on the CPU are such sums). Integer values (shapes, indices, a Cast to an integer, an
ArgMax, an Equal) must come out exact: a Cast to an integer is decided if both ends truncate to the
same integer, an ArgMax if one entry's lower end is above every other entry's upper end (or at it,
for an entry after it), an Equal if the two are the same point or disjoint; else the node raises
Undecided. The intervals are tight on small intervals (a cell of cctsdb_yolo's patch position, every
input fixed but the cast ones) and loose on wide ones.

Syntax:
          bounds = OnnxIntervals.load(path)
          bounds = OnnxIntervals(network)
          lo_y, hi_y = bounds(lo, hi)
          proven = excludes(lo_y, hi_y, polytopes)

Inputs:
          path - the ONNX file of the network, loaded in float64
          network - an OnnxNetwork loaded in float64; any other dtype raises ValueError
          lo - the lower end of the input interval, flat float64 array (n)
          hi - the upper end of the input interval, flat float64 array (n)
          lo_y - the lower end of the output interval, flat float64 array (m)
          hi_y - the upper end of the output interval, flat float64 array (m)
          polytopes - the unsafe polytopes [(A, b)], A y <= b

Outputs:
          lo_y - the lower end of the output enclosure, flat float64 array (m)
          hi_y - the upper end of the output enclosure, flat float64 array (m)
          proven - whether no output of the interval [lo_y, hi_y] lies in a polytope: in each one a
            row whose least value on the interval, rounded down, is above 0

See also: cora.nn.onnx_network, cora.nn.onnx_attack, cora.nn.verify, docs/nn_verification.md
"""

# Authors:       Claude Opus 5.5
# Written:       29-November-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import math

import numpy as np
import torch


class Undecided(ArithmeticError):
    """An integer or Boolean value that the intervals do not decide (a Cast across an integer, an
    ArgMax of overlapping entries), or a division by an interval that holds 0."""


class Iv:
    """An interval of a float tensor: lo <= hi, both float64 on the CPU."""

    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi

    @classmethod
    def point(cls, value):
        """The point interval of an exact float64 tensor."""
        value = value.to(torch.float64)
        return cls(value, value)

    def is_point(self):
        """Whether lo = hi everywhere."""
        return bool(torch.equal(self.lo, self.hi))


class OnnxIntervals:
    """The interval enclosure of an OnnxNetwork's output on input intervals (see the module)."""

    def __init__(self, network):
        if network.dtype != torch.float64:
            # constants of a float32 network may be roundings of the file's float64 ones
            raise ValueError("OnnxIntervals: a network loaded in float64 expected")
        self.net = network.cast(device="cpu")
        self.net.straight_through = self.net.float_surrogate = False
        self.shape = list(self.net.input_shape)

    @classmethod
    def load(cls, path):
        """The enclosure of the ONNX file's network (loaded in float64)."""
        from .onnx_network import OnnxNetwork

        return cls(OnnxNetwork.load(path, dtype=torch.float64))

    def __call__(self, lo, hi):
        """(lo, hi) of the flat output (float64 arrays) for the flat input interval [lo, hi]."""
        values = {k: (Iv.point(v) if v.is_floating_point() else v)
                  for k, v in self.net.constants.items()}
        x_lo = torch.as_tensor(np.asarray(lo, dtype=np.float64)).reshape(self.shape)
        x_hi = torch.as_tensor(np.asarray(hi, dtype=np.float64)).reshape(self.shape)
        values[self.net.input_name] = Iv(x_lo, x_hi)
        for op, ins, outs, attrs in self.net.nodes:
            args = [values[name] if name else None for name in ins]
            result = self._node(op, args, attrs)
            for name, value in zip(outs, result if isinstance(result, tuple) else (result,),
                                   strict=False):
                values[name] = value
        out = values[self.net.output_name]
        if not isinstance(out, Iv):
            out = Iv.point(out)
        return out.lo.reshape(-1).numpy(), out.hi.reshape(-1).numpy()

    # nodes --------------------------------------------------------------------------------------
    def _node(self, op, args, attrs):
        """One node on interval and exact arguments."""
        if not any(isinstance(a, Iv) for a in args):
            out = self.net._run(op, args, attrs)
            if torch.is_tensor(out) and out.is_floating_point():
                if op not in EXACT_FLOAT_SOURCES:
                    raise NotImplementedError(f"OnnxIntervals: {op} of integers to floats")
                big = args[0].numel() and float(args[0].double().abs().max()) > 2.0**53
                if op == "Cast" and big:
                    raise NotImplementedError("OnnxIntervals: Cast of an integer beyond 2^53")
                return Iv.point(out)
            return out
        if op == "Shape":
            return self.net._run(op, [args[0].lo], attrs)
        if op in MONOTONE:
            low = self.net._run(op, [a.lo if isinstance(a, Iv) else a for a in args], attrs)
            high = self.net._run(op, [a.hi if isinstance(a, Iv) else a for a in args], attrs)
            return Iv(low, high)
        handler = getattr(self, "_iv_" + op, None)
        if handler is None:
            raise NotImplementedError(f"OnnxIntervals: the operator {op} on intervals")
        return handler(args, attrs)

    # NOLINTBEGIN(naming): the handlers carry the ONNX operator names (_node dispatches on them)
    def _iv_Add(self, a, _):
        x, y = _iv(a[0]), _iv(a[1])
        return _outward(x.lo + y.lo, x.hi + y.hi)

    def _iv_Sub(self, a, _):
        x, y = _iv(a[0]), _iv(a[1])
        return _outward(x.lo - y.hi, x.hi - y.lo)

    def _iv_Neg(self, a, _):
        return Iv(-a[0].hi, -a[0].lo)

    def _iv_Mul(self, a, _):
        x, y = _iv(a[0]), _iv(a[1])
        products = [x.lo * y.lo, x.lo * y.hi, x.hi * y.lo, x.hi * y.hi]
        return _outward(_least(products), _largest(products))

    def _iv_Div(self, a, _):
        x, y = _iv(a[0]), _iv(a[1])
        if bool(((y.lo <= 0) & (y.hi >= 0)).any()):
            raise Undecided("OnnxIntervals: a division by an interval that holds 0")
        quotients = [x.lo / y.lo, x.lo / y.hi, x.hi / y.lo, x.hi / y.hi]
        return _outward(_least(quotients), _largest(quotients))

    def _iv_Sqrt(self, a, _):
        x = a[0]
        if bool((x.lo < 0).any()):
            raise Undecided("OnnxIntervals: the square root of an interval below 0")
        return _outward(torch.sqrt(x.lo), torch.sqrt(x.hi))

    def _iv_ReduceSum(self, a, attrs):
        # the sums of the ends, each moved out by gamma_n of the sum of the terms' magnitudes
        x = a[0]
        low, high = (self.net._op_ReduceSum([end, *a[1:]], attrs) for end in (x.lo, x.hi))
        n = max(1, x.lo.numel() // max(1, low.numel()))
        gamma = _gamma(n + 1)
        size = self.net._op_ReduceSum([torch.maximum(x.lo.abs(), x.hi.abs()), *a[1:]], attrs)
        slack = size * gamma * (1.0 + 4.0 * gamma) + (n + 1) * TINY
        return _outward(low - slack, high + slack)

    def _iv_ReduceMean(self, a, attrs):
        # the sum, then a division by the count of its terms (exact as a float64 constant)
        total = self._iv_ReduceSum(a, attrs)
        n = max(1, a[0].lo.numel() // max(1, total.lo.numel()))
        return self._iv_Div([total, Iv.point(torch.tensor(float(n), dtype=torch.float64))], {})

    def _iv_Conv(self, a, attrs):
        w = _constant(a[1], "Conv")
        k = int(math.prod(w.shape[1:]))  # products of one output: in channels per group, kernel
        bias = _constant(a[2], "Conv") if len(a) > 2 and a[2] is not None else None
        return self._linear(a[0], lambda x, m, b: self.net._op_Conv([x, m, b], attrs), w, bias, k)

    def _iv_MatMul(self, a, _):
        x, y = _iv(a[0]), _iv(a[1])
        if not y.is_point() and x.is_point():
            # a constant matrix times an interval: the same bound, the matrix on the left
            return self._linear(y, lambda v, w, _b: torch.matmul(w, v), x.lo, None,
                                int(x.lo.shape[-1]))
        m = _constant(y, "MatMul")
        return self._linear(x, lambda v, w, _b: torch.matmul(v, w), m, None,
                            int(m.shape[0] if m.dim() == 1 else m.shape[-2]))

    def _iv_Gemm(self, a, attrs):
        if attrs.get("alpha", 1.0) != 1.0 or attrs.get("beta", 1.0) != 1.0:
            raise NotImplementedError("OnnxIntervals: Gemm with alpha or beta other than 1")
        m = _constant(a[1], "Gemm")
        bias = _constant(a[2], "Gemm") if len(a) > 2 and a[2] is not None else None
        k = int(m.shape[1] if attrs.get("transB", 0) else m.shape[0])
        return self._linear(a[0], lambda x, w, b: self.net._op_Gemm([x, w, b], attrs), m,
                            bias, k)

    def _iv_Cast(self, a, attrs):
        from onnx import TensorProto

        x, to = a[0], attrs["to"]
        if to in (TensorProto.FLOAT, TensorProto.DOUBLE, TensorProto.FLOAT16):
            return x  # a float network in real arithmetic: no rounding
        if to == TensorProto.BOOL:
            zero = (x.lo == 0) & (x.hi == 0)
            if not bool((zero | (x.lo > 0) | (x.hi < 0)).all()):
                raise Undecided("OnnxIntervals: a Cast to bool of an interval that holds 0")
            return ~zero
        if not bool((torch.isfinite(x.lo) & torch.isfinite(x.hi)).all()):
            raise Undecided("OnnxIntervals: a Cast to an integer of an unbounded value")
        low, high = torch.trunc(x.lo), torch.trunc(x.hi)
        if not torch.equal(low, high):
            raise Undecided("OnnxIntervals: a Cast to an integer across an integer")
        return low.to(torch.int64)

    def _iv_Equal(self, a, _):
        x, y = _iv(a[0]), _iv(a[1])
        same = (x.lo == x.hi) & (y.lo == y.hi) & (x.lo == y.lo)
        apart = (x.hi < y.lo) | (y.hi < x.lo)
        if not bool((same | apart).all()):
            raise Undecided("OnnxIntervals: an Equal of overlapping intervals")
        return same

    def _iv_ArgMax(self, a, attrs):
        x, axis = a[0], attrs.get("axis", 0) % a[0].lo.dim()
        if attrs.get("select_last_index", 0):
            raise NotImplementedError("OnnxIntervals: ArgMax with select_last_index")
        keep = bool(attrs.get("keepdims", 1))
        j = torch.argmax(x.lo, dim=axis, keepdim=True)  # the only possible one: the first
        top = torch.gather(x.lo, axis, j)
        index = torch.arange(x.lo.shape[axis]).reshape(
            [-1 if d == axis else 1 for d in range(x.lo.dim())])
        # every entry before j strictly below, every entry after at most at j's lower end
        below = torch.where(index < j, x.hi < top, x.hi <= top)
        below = below | (index == j)
        if not bool(below.all()):
            raise Undecided("OnnxIntervals: an ArgMax of overlapping entries")
        return j if keep else j.squeeze(axis)

    # NOLINTEND(naming)

    def _linear(self, x, apply, w, bias, k):
        """The enclosure of apply(x, w, bias), linear in x with constant w and bias (k products
        per output): the center's image, its rounding bound and the radius' image (module)."""
        x = _iv(x)
        c = 0.5 * x.lo + 0.5 * x.hi
        r = torch.nextafter(torch.maximum(x.hi - c, c - x.lo), _inf(c))
        y = apply(c, w, bias)
        # gamma (|W| |c| + |b|) + |W| r in one map of |W| (nonnegative terms: their own
        # rounding within the factor 1 + 8 gamma)
        gamma = _gamma(k + 2)
        radius = apply(gamma * c.abs() + r, w.abs(), None if bias is None else gamma * bias.abs())
        radius = radius * (1.0 + 8.0 * gamma) + (k + 2) * TINY
        radius = torch.nextafter(radius, _inf(radius))
        return _outward(y - radius, y + radius)


def excludes(lo, hi, polytopes):
    """Whether no output of the interval [lo, hi] (flat float64 arrays) lies in the union of the
    polytopes [(A, b)] (A y <= b): in each one, a row whose least value on the interval, rounded
    down (gamma_(m+1) of its terms), is above 0."""
    lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        return False
    for A, b in polytopes:
        A, b = np.asarray(A, dtype=np.float64), np.asarray(b, dtype=np.float64)
        least = np.minimum(A * lo, A * hi).sum(axis=1) - b
        size = (np.abs(A) * np.maximum(np.abs(lo), np.abs(hi))).sum(axis=1) + np.abs(b)
        gamma = float(_gamma(A.shape[1] + 2))
        bound = least - (gamma * size * (1.0 + 4.0 * gamma) + (A.shape[1] + 2) * TINY)
        if not np.any(np.nextafter(bound, -np.inf) > 0.0):
            return False
    return True


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

UNIT = 2.0**-53  # float64's unit roundoff
TINY = 2.0**-1074  # the least float64 step, an underflow's error at most
MONOTONE = frozenset({  # nondecreasing in each float argument, no arithmetic: exact on the ends
    "Reshape", "Flatten", "Transpose", "Squeeze", "Unsqueeze", "Slice", "Gather", "Concat",
    "Expand", "Identity", "Dropout", "Relu", "Max", "Min", "Clip", "MaxPool", "Resize",
    "Upsample", "Where", "ScatterND", "Pad"})
EXACT_FLOAT_SOURCES = frozenset({"Cast", "ConstantOfShape"})  # floats from integers, exactly


def _gamma(k):
    """gamma_k = k u / (1 - k u), the relative error bound of a sum of k terms (Higham)."""
    return k * UNIT / (1.0 - k * UNIT)


def _iv(value):
    """An interval argument (an exact float value as its point)."""
    return value if isinstance(value, Iv) else Iv.point(value)


def _constant(value, op):
    """The exact tensor of a constant argument (a point interval)."""
    if isinstance(value, Iv):
        if not value.is_point():
            raise NotImplementedError(f"OnnxIntervals: {op} with interval weights")
        return value.lo
    return value.to(torch.float64)


def _inf(t):
    """+inf of t's dtype and shape (nextafter's direction)."""
    return torch.full_like(t, math.inf)


def _outward(lo, hi):
    """The interval of rounded ends one float64 step outward (a NaN end: Undecided)."""
    if bool(torch.isnan(lo).any() or torch.isnan(hi).any()):
        raise Undecided("OnnxIntervals: an undefined value (inf - inf, 0 inf)")
    return Iv(torch.nextafter(lo, -_inf(lo)), torch.nextafter(hi, _inf(hi)))


def _least(terms):
    """The elementwise least of tensors."""
    out = terms[0]
    for t in terms[1:]:
        out = torch.minimum(out, t)
    return out


def _largest(terms):
    """The elementwise largest of tensors."""
    out = terms[0]
    for t in terms[1:]:
        out = torch.maximum(out, t)
    return out

# ----------------------------------------  END OF CODE  ----------------------------------------- #
