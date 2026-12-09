"""onnx_attack - falsification on the ONNX model itself, for a network the C++ verifier cannot take

A network that does not lower to a cora.nn.NeuralNetwork (int8 quantization, a Cast of an input to
an integer, operators without a layer) is still attacked: every candidate runs through onnxruntime,
the scoring's own replay, so the points are judged by the model exactly as the scoring computes it,
and only a point that the confirm callback takes (the scoring's check and the robust check of
cora.nn.verify) is sat. A case whose free inputs all reach the graph only through a Cast to an
integer type (cctsdb_yolo's patch position: Gather of one element, then Cast to int64) is a finite
set of cells, on each of which the cast values are constant; each cell's point runs (IntegerCells).
Any other case: the interval's center, then signed gradient steps from it and from random points,
the gradient that of the float surrogate of cora.nn.onnx_network.OnnxNetwork (QuantizeLinear's round
and clip dropped, the gradient of the quantized network being 0 almost everywhere), every iterate
replayed by onnxruntime; random points alone where OnnxNetwork cannot run the graph. An
int8-quantized graph's int8 products saturate on an AVX2 CPU (the scoring's;
cora.nn.quantized_replay), and its outputs there are those of another network: a candidate must lie
in the unsafe set there too (the AVX2 replay, before the confirm callback), and the gradient is that
of the sum of the case's losses in the float surrogate and in its copy that saturates as AVX2
(Avx2Replay.surrogate), both CPUs at once (the float surrogate's alone reaches 0.918 on one and 0.5
on the other).

Syntax:
          attack = OnnxAttack(onnx_path, prop)
          attack = OnnxAttack(onnx_path, prop, network)
          attack = OnnxAttack(onnx_path, prop, network, seed)
          x, y, stats = attack.run(deadline, confirm)
          cells = IntegerCells.of(network, case)
          cells = IntegerCells.of(network, case, dtype)

Inputs:
          onnx_path - the ONNX file of the network
          prop - the property, a cora.nn.vnnlib.Property of output polytopes
          network - the OnnxNetwork of the file, for the gradients; None: random points only
          seed - the seed of the random points (default 0)
          deadline - the time (time.monotonic()) after which the search stops
          confirm - the callback that takes a point x and returns its output, or None if the point
            is no counterexample
          case - one case of the property: an interval of the inputs and the unsafe polytopes
          dtype - the dtype in which the interval is read (default float32)

Outputs:
          x - the first point that confirm takes (n), None if there is none before the deadline
          y - the output of the network at x (m)
          stats - the counts of points, gradients and cells that the search tried
          cells - the cells of the case, None if the case is no set of cells

See also: cora.nn.verify, cora.nn.counterexample, cora.nn.onnx_network, docs/nn_verification.md
"""

# Authors:       Claude Opus 5.5
# Written:       29-November-2026
# Last update:   29-November-2026 (the AVX2 replay of int8 graphs)
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import itertools
import math
import time

import numpy as np

from . import counterexample


class OnnxAttack:
    """The attack on the ONNX model of a property's cases (cora.nn.vnnlib.Property of output
    polytopes); network the OnnxNetwork of the file for the gradients (None: random points)."""

    def __init__(self, onnx_path, prop, network=None, seed=0):
        self.onnx_path, self.prop, self.network = onnx_path, prop, network
        self.session = counterexample._session_v1(onnx_path)
        inputs = self.session.get_inputs()
        self.feeds = [(i.name, [d if isinstance(d, int) and d > 0 else 1 for d in i.shape])
                      for i in inputs]
        # several rows per run if every input has a free leading (batch) axis
        self.batched = all(i.shape and not isinstance(i.shape[0], int) for i in inputs)
        self.dtype = counterexample.ORT_DTYPES.get(inputs[0].type, np.float32)
        self.rng = np.random.default_rng(seed)
        self.surrogate = None  # the float surrogate of the network, made at the first gradient
        self.rejected = set()  # the points that confirm did not take (a corner, met again)
        self.stats = {"onnx_attack_points": 0, "onnx_attack_gradients": 0, "onnx_attack_cells": 0}
        # an int8 graph's AVX2 replay (cora.nn.quantized_replay) and its saturating surrogate
        self.avx2 = None if network is None else counterexample.avx2_replay(onnx_path, network)
        self.saturating = None
        if self.avx2 is not None:
            self.stats["onnx_attack_avx2_rejected"] = 0

    def outputs(self, x):
        """The onnxruntime outputs (B, m) (float64) of the rows x (B, n) in the input type."""
        x = np.asarray(x, dtype=self.dtype).reshape(len(x), -1)
        self.stats["onnx_attack_points"] += len(x)
        if self.batched and len(x) > 1:
            return self._run(x, len(x))
        return np.concatenate([self._run(row[None], 1) for row in x])

    def losses(self, case, y):
        """The loss of each output row of y (B, m) for the case: the least over its polytopes of
        the largest row A_i y - b_i; at most 0 inside the unsafe set."""
        out = np.full(len(y), np.inf)
        for A, b in case.polytopes:
            out = np.minimum(out, (y @ A.T - b).max(axis=1))
        return out

    def run(self, deadline, confirm):
        """(x, y, stats) of the first point that the confirm callback takes (confirm(x): the
        output or None), x None if none before the deadline: the cells of each case that is a
        set of cells, then the search on the intervals of the others, case by case in turns."""
        searches = []
        for case in self.prop.cases:
            cells = IntegerCells.of(self.network, case, self.dtype)
            if cells is not None and cells.count <= MAX_CELLS:
                found = self._cells(case, cells, deadline, confirm)
                if found is not None:
                    return (*found, self.stats)
            else:
                searches.append(self._search(case, confirm))
        # the intervals in turns, one step of each search at a time
        while searches and time.monotonic() < deadline:
            for search in list(searches):
                found = next(search, STOP)
                if found is STOP:
                    searches.remove(search)
                elif found is not None:
                    return (*found, self.stats)
                if time.monotonic() >= deadline:
                    break
        return None, None, self.stats

    # the phases ---------------------------------------------------------------------------------
    def _cells(self, case, cells, deadline, confirm):
        """(x, y) of a cell's point that confirm takes, or None: every cell's point, in batches."""
        points = cells.points()
        for k in range(0, len(points), CELL_BATCH):
            if time.monotonic() >= deadline:
                return None
            batch = points[k : k + CELL_BATCH]
            self.stats["onnx_attack_cells"] += len(batch)
            found = self._try(case, batch, confirm)
            if found is not None:
                return found
        return None

    def _search(self, case, confirm):
        """The search on the case's interval as a generator: each step yields (x, y) of a confirmed
        point or None. The center first, then signed gradient steps of the surrogate from the
        center and from random points (random points alone without a gradient)."""
        lo, hi = _float_box(case.lo, case.hi, self.dtype)
        width = hi - lo
        center = np.clip(lo + 0.5 * width, lo, hi).astype(self.dtype)
        yield self._try(case, center[None], confirm)
        for restart in itertools.count():
            x = center if restart == 0 else self.rng.uniform(lo, hi).astype(self.dtype)
            step = FIRST_STEP
            for _ in range(STEPS_PER_RESTART):
                g = self._gradient(case, x)
                if g is None or not np.any(g):
                    # no gradient: a random corner of the interval
                    x = np.where(self.rng.random(len(x)) < 0.5, lo, hi).astype(self.dtype)
                    yield self._try(case, x[None], confirm)
                    break
                x = np.clip(x - step * np.sign(g) * width, lo, hi).astype(self.dtype)
                yield self._try(case, x[None], confirm)
                step = max(MIN_STEP, step * STEP_DECAY)

    def _try(self, case, x, confirm):
        """(x, y) of the first row of x (B, n) inside the unsafe set by onnxruntime (the least
        loss first) that confirm takes, or None."""
        y = self.outputs(x)
        loss = self.losses(case, y)
        for k in np.argsort(loss, kind="stable"):
            if loss[k] > 0.0:
                break
            key = np.asarray(x[k], dtype=self.dtype).tobytes()
            if key in self.rejected:
                continue
            avx2 = self._avx2(x[k]) if self.avx2 is not None else None
            if avx2 is not None and not self._inside(case, avx2, y[k]):
                # outside the unsafe set on an AVX2 CPU (the scoring's): the search goes on
                self.stats["onnx_attack_avx2_rejected"] += 1
                self.rejected.add(key)
                continue
            confirmed = confirm(x[k])
            if confirmed is not None:
                return x[k], np.asarray(confirmed)
            self.rejected.add(key)
        return None

    def _gradient(self, case, x):
        """The gradient of the case's loss in the float surrogate at x (n,), or None where the
        OnnxNetwork cannot run the graph or its output does not depend on the input."""
        if self.network is None:
            return None
        import torch

        try:
            if self.surrogate is None:
                self.surrogate = self.network.cast(dtype=torch.float32, device="cpu")
                self.surrogate.float_surrogate = True
                if self.avx2 is not None:
                    self.saturating = self.avx2.surrogate(self.surrogate)
            p = torch.from_numpy(np.asarray(x, dtype=np.float32)).requires_grad_(True)
            # the sum of the case's losses in the surrogates (the AVX2 one: both CPUs at once)
            loss = 0.0
            for surrogate in (self.surrogate, self.saturating):
                if surrogate is None:
                    continue
                y = surrogate(p[None])[0].double()
                loss = loss + min((torch.from_numpy(A) @ y - torch.from_numpy(b)).max()
                                  for A, b in case.polytopes)
            if not torch.is_tensor(loss) or not loss.requires_grad:
                return None
            (g,) = torch.autograd.grad(loss, p)
        except (RuntimeError, ValueError, NotImplementedError, TypeError, KeyError):
            self.network = None  # a graph the surrogate cannot run or differentiate: no more
            return None
        self.stats["onnx_attack_gradients"] += 1
        return g.numpy().astype(np.float64)

    def _inside(self, case, avx2, y):
        """Whether the AVX2 replay's output avx2 (1, m) lies in the case's unsafe set as the
        robust check takes it: inside, on a face only where onnxruntime's output y (m,) is the
        same (the check's margin is that of a row with one value in every replay)."""
        loss = self.losses(case, avx2)[0]
        return loss < 0.0 or (loss == 0.0 and np.array_equal(avx2[0], y))

    def _avx2(self, x):
        """The AVX2 replay's outputs (1, m) (float64) of the row x (n,) in the input type; None
        if it fails (then no more AVX2 replays)."""
        feeds, at = {}, 0
        row = np.asarray(x, dtype=self.dtype)
        for name, shape in self.feeds:
            size = math.prod(shape)
            feeds[name] = row[at : at + size].reshape(shape)
            at += size
        try:
            return np.asarray(self.avx2.run(feeds)[0], dtype=np.float64).reshape(1, -1)
        except Exception as error:  # noqa: BLE001  a replay that fails: none (confirm's alone)
            self.avx2 = None
            self.stats["onnx_attack_avx2_error"] = f"{type(error).__name__}: {error}"[:200]
            return None

    def _run(self, x, rows):
        """One onnxruntime run of the rows x (rows, n), each input its slice of the flat row."""
        feeds, at = {}, 0
        for name, shape in self.feeds:
            size = math.prod(shape)
            feeds[name] = x[:, at : at + size].reshape([rows, *shape[1:]] if rows > 1 else shape)
            at += size
        y = self.session.run(None, feeds)[0]
        return np.asarray(y, dtype=np.float64).reshape(rows, -1)


class IntegerCells:
    """The cells of a case whose free inputs (lo < hi) are each read by the graph only through a
    Cast to an integer type, of a Gather of that one element of the flat input (cctsdb_yolo's
    patch position): the integer values each such input takes on the interval, all their
    combinations. On a cell the network is a function of the fixed inputs alone. ONNX's Cast to
    an integer truncates: the values of input i on [lo_i, hi_i] (read in float32 or as a real)
    are the integers from trunc(lo_i) to trunc(hi_i), the bounds' float32 roundings too."""

    def __init__(self, case, free, values, dtype):
        self.case, self.free, self.values, self.dtype = case, free, values, dtype
        self.count = math.prod(len(v) for v in values)

    @classmethod
    def of(cls, network, case, dtype=np.float32):
        """The cells of the case on the OnnxNetwork's graph, or None if a free input is read
        otherwise (or the network is None or of an input with more than one axis)."""
        free = np.flatnonzero(case.hi > case.lo)
        if network is None or len(free) == 0 or len(network.input_shape) != 1:
            return None
        cast_only = _cast_only_inputs(network)
        if not all(int(i) in cast_only for i in free):
            return None
        values = []
        for i in free:
            low = min(case.lo[i], float(np.asarray(case.lo[i], dtype=dtype)))
            high = max(case.hi[i], float(np.asarray(case.hi[i], dtype=dtype)))
            values.append(np.arange(math.trunc(low), math.trunc(high) + 1, dtype=np.int64))
        return cls(case, free, values, dtype)

    def cells(self):
        """The integer values (count, len(free)) of the free inputs, cell by cell."""
        grids = np.meshgrid(*self.values, indexing="ij")
        return np.stack([g.reshape(-1) for g in grids], axis=1)

    def boxes(self, cell):
        """The input intervals [(lo, hi)] (float64) of a cell (its integers, one per free input)
        that cover it: the interval in the reals and the float32 interval (the bounds rounded to the
        nearest float32, as the scoring reads them), each free input cut to the values that truncate
        to its integer; an interval that misses the cell left out. Both, not their hull: a fixed
        input is then a point in each (an interval of one float32 step loses the tightness of the
        enclosures, cora.nn.onnx_intervals, through deep networks)."""
        out = []
        for lo, hi in ((self.case.lo, self.case.hi),
                       (self.case.lo.astype(np.float32), self.case.hi.astype(np.float32))):
            lo, hi = np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64)
            for j, i in enumerate(self.free):
                k = float(cell[j])
                low = k if k > 0 else np.nextafter(k - 1.0, np.inf)
                high = np.nextafter(k + 1.0, -np.inf) if k >= 0 else k
                lo[i], hi[i] = max(lo[i], low), min(hi[i], high)
            if np.all(lo <= hi):
                out.append((lo, hi))
        return out

    def excluded(self, intervals, deadline, workers=1):
        """True if no cell's intervals reach the case's unsafe set by the enclosures of intervals
        (an OnnxIntervals), False at the first cell that may (an undecided node, or an output
        bound in a polytope), None at the deadline; the cells on workers threads."""
        from concurrent.futures import ThreadPoolExecutor

        import torch

        from .onnx_intervals import Undecided, excludes

        def one(cell):
            if time.monotonic() >= deadline:
                return None
            try:
                return all(excludes(*intervals(lo, hi), self.case.polytopes)
                           for lo, hi in self.boxes(cell))
            except (Undecided, NotImplementedError):
                return False

        threads = torch.get_num_threads()
        torch.set_num_threads(1)  # one small convolution per thread, the cells in parallel
        try:
            with ThreadPoolExecutor(max(1, workers)) as pool:
                for result in pool.map(one, self.cells()):
                    if result is not True:
                        pool.shutdown(cancel_futures=True)
                        return result
        finally:
            torch.set_num_threads(threads)
        return True

    def points(self):
        """A point (count, n) in the input type in each cell that the float32 interval meets, the
        fixed inputs at their value: each free input at its integer plus a half, clipped to the
        interval; a cell the interval only meets in the reals (no float32 point) is left out."""
        lo, hi = _float_box(self.case.lo, self.case.hi, self.dtype)
        cells = self.cells()
        x = np.repeat(lo[None].astype(self.dtype), len(cells), axis=0)
        x[:, self.free] = np.clip(cells + 0.5, lo[self.free], hi[self.free]).astype(self.dtype)
        keep = np.all(np.trunc(x[:, self.free].astype(np.float64)) == cells, axis=1)
        return x[keep]


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

MAX_CELLS = 1 << 16  # cells of a case at most, else the search on its interval
CELL_BATCH = 64  # cells' points per onnxruntime call (one run each without a batch axis)
FIRST_STEP = 0.5  # of the interval's width, the first signed step (from the center: a corner)
STEP_DECAY = 0.7  # each further step of a restart this much shorter
MIN_STEP = 0.01  # of the interval's width, the shortest step
STEPS_PER_RESTART = 12  # signed steps from one starting point
STOP = object()  # a search that has ended


def _float_box(lo, hi, dtype):
    """The interval in the input type, inside [lo, hi]: the least value at or above lo and the
    largest at or below hi (float64 arrays of values of dtype); a bound between two values of a
    degenerate interval (lo = hi) is its nearest value."""
    low, high = np.asarray(lo, dtype=dtype), np.asarray(hi, dtype=dtype)
    low = np.where(low < lo, np.nextafter(low, dtype(np.inf)), low)
    high = np.where(high > hi, np.nextafter(high, dtype(-np.inf)), high)
    fixed = low > high
    nearest = np.asarray(lo, dtype=dtype)
    return (np.where(fixed, nearest, low).astype(np.float64),
            np.where(fixed, nearest, high).astype(np.float64))


def _cast_only_inputs(network):
    """The flat indices of the input that the graph reads only by a Gather of one constant index
    on axis 0 whose value only Casts to an integer type read (every other read of the input, a
    Slice of constant bounds, reads its range; any other node reads all of it)."""
    from onnx import TensorProto

    integers = {TensorProto.INT8, TensorProto.INT16, TensorProto.INT32, TensorProto.INT64,
                TensorProto.UINT8, TensorProto.UINT16, TensorProto.UINT32, TensorProto.UINT64}
    readers = {}
    for node in network.nodes:
        for name in node[1]:
            readers.setdefault(name, []).append(node)
    n, constants = network.num_inputs, network.constants
    cast, other = set(), np.zeros(n, dtype=bool)
    for op, ins, outs, attrs in readers.get(network.input_name, []):
        if op == "Gather" and ins[0] == network.input_name and ins[1] in constants:
            index = constants[ins[1]]
            if index.numel() == 1 and attrs.get("axis", 0) == 0 and index.dim() == 0:
                i = int(index) % n
                users = readers.get(outs[0], [])
                if users and all(u[0] == "Cast" and u[3].get("to") in integers for u in users):
                    cast.add(i)
                else:
                    other[i] = True
                continue
        span = _constant_slice(op, ins, attrs, constants, network.input_name, n)
        if span is None:
            return set()
        other[span] = True
    return {i for i in cast if not other[i]}


def _constant_slice(op, ins, attrs, constants, input_name, n):
    """The indices that a Slice of the flat input with constant bounds reads (a slice object), or
    None for any other node."""
    if op != "Slice" or ins[0] != input_name:
        return None
    if "starts" in attrs:
        starts, ends = attrs["starts"], attrs["ends"]
        axes, steps = attrs.get("axes", [0]), [1]
    else:
        names = (list(ins[1:5]) + [""] * 4)[:4]
        args = [constants.get(name) if name else None for name in names]
        if args[0] is None or args[1] is None or any(
                name and name not in constants for name in names[2:]):
            return None
        starts, ends = args[0].tolist(), args[1].tolist()
        axes = args[2].tolist() if args[2] is not None else [0]
        steps = args[3].tolist() if args[3] is not None else [1]
    if len(starts) != 1 or axes[0] not in (0, -1) or steps[0] != 1:
        return None
    return slice(*slice(int(starts[0]), int(ends[0])).indices(n)[:2])

# ----------------------------------------  END OF CODE  ----------------------------------------- #
