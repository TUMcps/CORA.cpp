"""counterexample - VNN-COMP counterexamples: written in either format, checked as the scoring does

A counterexample is an input x and the network's output y. write_counterexample gives the text of
VNN-LIB 1.0 ((X_i v) ... (Y_j v)) or 2.0 (per variable a header "X float32 [1, 5]" and one value
per line); every value is printed so that it parses back to the same float32. check_counterexample
replays it as the VNN-COMP 2026 scoring does (vnncomp2026_results/SCORING, counterexamples.py and
counterexamples_v2.py, MIT licensed): the written outputs are ignored, onnxruntime on the CPU
computes them from x cast to the ONNX input type, the input constraints hold exactly (CORRECT) or
up to 1e-4 (CORRECT_UP_TO_TOLERANCE, which the scoring credits but which does not establish sat),
and the output constraints hold with tolerance 0, compared in the scoring's dtypes (1.0: inputs in
float32, the rows of A y in float64; 2.0: every comparison in the variables' float32). A 2.0
query of several networks (VNN-COMP 2026's equal-to and isomorphic-to pairs) names its ONNX files
by the network field of the instance; each network is replayed on its own inputs. RobustWitness
checks a CORRECT counterexample of output polytopes once more, robust to other CPUs' float32
kernels: the input as written in the interval, and every row of a polytope with a margin in three
replays (onnxruntime with and without graph optimizations, the network in float64), and in a
fourth for an int8-quantized graph: onnxruntime as an AVX2 CPU without VNNI computes it (the
scoring's, cora.nn.quantized_replay); repair pushes a witness short of it deeper by a few steps of
projected gradient descent.

Syntax:
          text = write_counterexample(x, y, prop)
          result, why = check_counterexample(onnx_path, vnnlib_path, text)
          result, why = check_counterexample(network_field, vnnlib_path, text)
          xw, y, verdict = RobustWitness(onnx_path, prop).check(x)
          xw, y, verdict = RobustWitness(onnx_path, prop).repair(x, deadline)

Inputs:
          x - the input of the counterexample, flat in C order (n)
          y - the output of the network at x, flat in C order (m)
          prop - the property, a cora.nn.vnnlib.Property
          onnx_path - the ONNX file of the network, plain or gzipped
          network_field - for a query of several networks, the text of its network field,
            "[('f', 'a.onnx'), ('g', 'b.onnx')]"
          vnnlib_path - the VNN-LIB file of the property
          text - the counterexample as written by write_counterexample
          deadline - the time (time.time()) after which the repair stops

Outputs:
          text - the counterexample in the VNN-LIB version of the property
          result - the scoring's verdict:
            CORRECT                   the input meets the input constraints, and the replayed
                                      output violates the property
            CORRECT_UP_TO_TOLERANCE   the same, the input constraints up to 1e-4 only
            SPEC_NOT_VIOLATED         the replayed output does not violate the property
            NO_CE                     no counterexample was given
            MALFORMED_CE              the text does not parse
            WRONG_SHAPE               the values do not fit the network's input and output
            UNSUPPORTED               the query has hidden variables, or uses what the parser lacks
          why - the reason of the verdict
          xw - the input as written, in the ONNX input type
          verdict - the dict of the judge, verdict["robust"] says whether the witness is robust

See also: cora.nn.vnnlib, docs/nn_verification.md
"""

# Authors:       Claude Opus 5.5
# Written:       21-November-2026
# Last update:   29-November-2026 (robust witnesses, the AVX2 replay of int8 graphs)
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import functools
import gzip
import math
import re
import time

import numpy as np


def write_counterexample(x, y, prop):
    """The counterexample text of the input x and output y (flat, C order) for the property's
    VNN-LIB version; values are float32 unless the 2.0 query declares another type. For a 2.0
    query of several networks, x and y are their inputs and outputs stacked in the order of
    declaration, and the text gives per network its inputs, then its outputs (as the scoring)."""
    x, y = np.asarray(x).reshape(-1), np.asarray(y).reshape(-1)
    if prop.version == 1:
        lines = [f"(X_{i} {_value_text(v, np.float32)})" for i, v in enumerate(x)]
        lines += [f"(Y_{j} {_value_text(v, np.float32)})" for j, v in enumerate(y)]
        return "(" + "\n".join(lines) + ")\n"
    xs, ys, out = iter(x), iter(y), []
    # per network (in the order of declaration) its inputs, then its outputs
    for net in prop.query.networks:
        for definitions, values in ((net.inputs, xs), (net.outputs, ys)):
            for d in definitions:
                key = d.dtype.name
                dims = ", ".join(str(s) for s in d.shape)
                out.append(f"{d.name} {TYPE_NAMES.get(key, 'real')} [{dims}]")
                out += [
                    _value_text(next(values), DTYPES.get(key, np.float64))
                    for _ in range(math.prod(d.shape))
                ]
    return "\n".join(out) + "\n"


def check_counterexample(onnx_path, vnnlib_path, content, vnnlib_text=None):
    """(result, why) of the counterexample text for the network and property, as the VNN-COMP 2026
    scoring decides it; the version comes from the property's header (vnnlib_text: read already)."""
    from .vnnlib import VERSION_2, read_text

    text = vnnlib_text if vnnlib_text is not None else read_text(vnnlib_path)
    if not content or len(content.strip()) < 2:
        return NO_CE, "no counterexample"
    return (_check_v2 if VERSION_2.search(text) else _check_v1)(onnx_path, text, content)


class RobustWitness:
    """The robust check of a counterexample of a property of output polytopes (VNN-LIB 1.0, or
    2.0 of one network). onnxruntime's float32 outputs depend on the CPU's kernels (AVX-512 or
    AVX2, fused or not, the order of sums): a witness within a few roundings of a face of its
    polytope can be sat on one machine and not on the scorer's. The written input (its printed
    decimals parsed back, in the ONNX input type) must lie in a case's interval with tolerance 0,
    and one polytope of that case must hold in each of three replays, onnxruntime on the CPU with
    all graph optimizations (the scoring's session, whose outputs are written) and with none, and
    the network in float64 (cora.nn.onnx_network.OnnxNetwork), every row with a margin: A_i y - b_i
    <= -need_i, need_i = max(ROBUST_TAU s_i, ROBUST_SPREAD spread_i), s_i = max(1, |A_i| |y|) the
    size of the row's terms and spread_i the largest difference of a float32 replay's row from the
    float64 one (the network's own float32 error, 1e-7 to 1e-4 of s_i on VNN-COMP's networks). A row
    whose value is the same in all three replays (no rounding: SAT encodings of 0/1 values, a ReLU's
    0) needs no margin. A witness short of it is pushed deeper by a short gradient descent from it
    (repair). An int8-quantized graph has a fourth replay, onnxruntime on an AVX2 CPU (avx2_replay:
    its int8 products saturate in int16, its outputs many quantization steps off the others'): each
    row there with a margin of need_i, ROBUST_TAU s_i at least (_avx2_slack)."""

    def __init__(self, onnx_path, prop, network=None):
        self.onnx_path, self.prop = onnx_path, prop
        self._network = network  # an OnnxNetwork of the file (any dtype), cast to float64 once
        self._float64 = None
        # each input's name and shape (several: the flat point joins them in the graph's order)
        sess = _session_v1(onnx_path)
        self.feeds = [(i.name, [d if isinstance(d, int) and d > 0 else 1 for d in i.shape])
                      for i in sess.get_inputs()]
        self.dtype = ORT_DTYPES.get(sess.get_inputs()[0].type, np.float32)
        self.avx2 = avx2_replay(onnx_path, network)  # an int8 graph's AVX2 replay, or None

    def written(self, x):
        """The input as the scoring reads it: the printed float32 decimals in the input type."""
        return np.array([float(_value_text(v, np.float32)) for v in np.asarray(x).reshape(-1)],
                        dtype=self.dtype)

    def outputs(self, x):
        """{replay: output (float64)} of the written input x (input type) in the three replays
        (four of an int8 graph)."""
        feeds, at = {}, 0
        for name, shape in self.feeds:
            size = math.prod(shape)
            feeds[name] = x[at : at + size].reshape(shape)
            at += size
        out = {}
        for name, sess in (("ort", _session_v1(self.onnx_path)),
                           ("ort_no_opt", _session_unoptimized(self.onnx_path))):
            y = sess.run(None, feeds)[0]
            out[name] = np.asarray(y, dtype=np.float64).reshape(-1)
        if self.avx2 is not None:
            try:
                out["avx2"] = np.asarray(self.avx2.run(feeds)[0], dtype=np.float64).reshape(-1)
            except Exception as error:  # noqa: BLE001  a replay that fails: the other three
                self.avx2, self.avx2_error = None, f"{type(error).__name__}: {error}"[:200]
        try:
            out["float64"] = self._forward(x.astype(np.float64)[None])[0]
        except (RuntimeError, ValueError, NotImplementedError, TypeError):
            pass  # a graph that OnnxNetwork cannot run batched: the two onnxruntime replays
        return out

    def judge(self, x, ys):
        """The robust check of the written input x with its replays' outputs ys: a dict of robust
        (bool), slack (the least over the polytopes of x's cases of the largest (A_i y - b_i +
        need_i) / s_i over its rows and replays, robust if <= 0; +inf for no case), margins
        ({replay: max_i (A_i y - b_i) / s_i} of that polytope) and polytope ((case, index))."""
        best = {"robust": False, "slack": math.inf, "margins": {}, "polytope": None}
        for k in self._cases(x):
            for index, (A, b) in enumerate(self.prop.cases[k].polytopes):
                rows = {name: A @ y - b for name, y in ys.items()}
                scale, need, exact = _need(A, ys, rows)
                slack = max(np.where(exact, -math.inf, (r + need) / scale).max()
                            for name, r in rows.items() if name != "avx2")
                if "avx2" in rows:
                    slack = max(slack, _avx2_slack(rows, scale, need, exact))
                if slack < best["slack"]:
                    best = {"robust": bool(slack <= 0.0), "slack": float(slack),
                            "margins": {n: float((r / scale).max()) for n, r in rows.items()},
                            "polytope": (k, index)}
        return best

    def check(self, x):
        """(written input, ORT output (float32, as written), judge's dict) of the input x."""
        xw = self.written(x)
        ys = self.outputs(xw)
        return xw, ys["ort"].astype(np.float32), self.judge(xw, ys)

    def repair(self, x, deadline):
        """A robust witness (input, ORT output, judge's dict) pushed deeper from x into its best
        polytope by at most REPAIR_STEPS steps of projected gradient descent before the deadline;
        else None. The loss is the float64 network's hinge of the rows short of twice their need
        at x; each step a signed one scaled by the interval's width, kept if it lowers the loss,
        else halved from the best point; the best point checked once its loss is 0."""
        import torch

        xw = self.written(x)
        ys = self.outputs(xw)
        verdict = self.judge(xw, ys)
        if verdict["polytope"] is None:
            return None
        k, index = verdict["polytope"]
        A, b = self.prop.cases[k].polytopes[index]
        scale, need, exact = _need(A, ys, {n: A @ y - b for n, y in ys.items()})
        # the depth sought, relative to the rows' size; exact rows only kept at most 0
        depth = np.where(exact, 0.0, 2.0 * need / scale)
        lo, hi = self._inner_box(self.prop.cases[k])
        width = hi - lo
        net = self._net()
        At, bt = torch.from_numpy(A), torch.from_numpy(b)
        st, dt = torch.from_numpy(scale), torch.from_numpy(depth)
        point = np.clip(xw.astype(np.float64), lo, hi)
        best = self._shortfall(point[None], A, b, scale, depth)[0]
        length, current = REPAIR_FIRST_STEP, point
        for _ in range(REPAIR_STEPS):
            if time.monotonic() > deadline:
                return None
            p = torch.from_numpy(current).requires_grad_(True)
            loss = torch.relu((net(p[None])[0] @ At.T - bt) / st + dt).sum()
            if loss.item() > 0.0:
                (g,) = torch.autograd.grad(loss, p)
                direction = -np.sign(g.numpy()) * width
                if not np.any(direction):
                    return None
                # the signed step; one that does not lower the loss halved from the best point
                current = np.clip(current + length * direction, lo, hi)
                value = self._shortfall(current[None], A, b, scale, depth)[0]
                if value < best:
                    point, best = current, value
                else:
                    current, length = point, 0.5 * length
            if best == 0.0:
                xr, yr, verdict = self.check(point)
                if verdict["robust"]:
                    return xr, yr, verdict
                return None
        return None

    def _shortfall(self, x, A, b, scale, depth):
        """The repair's loss of each row of x: the sum of the relative rows (A_i y - b_i) /
        scale_i short of the depth, in the float64 network (0: every row deep enough)."""
        r = (self._forward(x) @ A.T - b) / scale
        return np.maximum(r + depth, 0.0).sum(axis=1)

    def _inner_box(self, case):
        """The case's interval in the input type, one rounding inside each face where it is wider
        (the written values then off its faces, whatever the bounds' rounding)."""
        lo, hi = case.lo.astype(self.dtype), case.hi.astype(self.dtype)
        up, down = np.nextafter(lo, hi), np.nextafter(hi, lo)
        wide = up < down
        return (np.where(wide, up, lo).astype(np.float64),
                np.where(wide, down, hi).astype(np.float64))

    def _cases(self, x):
        """The cases whose interval holds x with tolerance 0, compared in the input type (the
        scoring's: NumPy 2 compares a float32 input with the bound rounded to float32)."""
        return [k for k, c in enumerate(self.prop.cases)
                if np.all(x >= c.lo.astype(self.dtype)) and np.all(x <= c.hi.astype(self.dtype))]

    def _net(self):
        """The network in float64 (OnnxNetwork), loaded or cast once."""
        if self._float64 is None:
            import torch

            from .onnx_network import OnnxNetwork

            if self._network is None:
                self._float64 = OnnxNetwork.load(self.onnx_path, dtype=torch.float64)
            else:
                self._float64 = self._network.cast(dtype=torch.float64, device="cpu")
        return self._float64

    def _forward(self, x):
        """The float64 outputs (B, m) of the rows x (B, n), in chunks."""
        import torch

        net, out = self._net(), []
        with torch.no_grad():
            for k in range(0, len(x), REPAIR_CHUNK):
                out.append(net(torch.from_numpy(np.asarray(x[k:k + REPAIR_CHUNK],
                                                           dtype=np.float64))).numpy())
        return np.concatenate(out).reshape(len(x), -1)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

CORRECT = "correct"

CORRECT_UP_TO_TOLERANCE = "correct_up_to_tolerance"

SPEC_NOT_VIOLATED = "spec_not_violated"

NO_CE = "no_ce"

MALFORMED_CE = "malformed_ce"

WRONG_SHAPE = "wrong_shape"

UNSUPPORTED = "unsupported"

COUNTEREXAMPLE_ATOL = 1e-4  # the scoring's input tolerance (Settings.COUNTEREXAMPLE_ATOL)

# The robust margin of a row (RobustWitness): need_i = max(ROBUST_TAU s_i, ROBUST_SPREAD spread_i).
# The spread is the network's own float32 error: 4 times its replays' difference from float64
# (up to 8e-7 of s_i on soundnessbench_2026, 1.7e-4 on ml4acopf_2024, whose witnesses are 6e-3
# deep). The floor, 1e-7 of the row's terms (about one float32 rounding, 2^-23 relative), holds
# where the replays happen to agree. Of 1175 sat witnesses of polytope properties of one VNN-COMP
# 2026 run, this rejects 15, all of soundnessbench_2026 (of 42; its planted unsafe sets are at
# most about 1e-5 deep), among them the two that failed on another CPU (1.5e-7 and 4e-10 deep,
# both short under ORT_DISABLE_ALL); a floor of 1e-6 would reject 22, of 1e-5 41
ROBUST_TAU = 1e-7
ROBUST_SPREAD = 4.0
# The repair: a quick push only, then the search again (the attack goes on from its own points)
REPAIR_STEPS = 40  # projected gradient steps of a repair at most
REPAIR_SHARE = 0.05  # of the instance's time that the repairs may take in all, and of the time left
REPAIR_FIRST_STEP = 1e-3  # of the interval's width, the first step of a repair
REPAIR_CHUNK = 8  # points per float64 forward pass

ASSIGNMENT_HEADER = re.compile(r"^(\S+)\s+(\S+)\s+\[([0-9,\s]*)\]$")

DTYPES = {
    "F16": np.float16,
    "F32": np.float32,
    "F64": np.float64,
    "Real": np.float64,
    "Unknown": np.float64,
}

TYPE_NAMES = {
    "F16": "float16",
    "F32": "float32",
    "F64": "float64",
    "Real": "real",
    "Unknown": "real",
}

ORT_DTYPES = {
    "tensor(float16)": np.float16,
    "tensor(float)": np.float32,
    "tensor(double)": np.float64,
}


def _value_text(v, dtype):
    """A value as the shortest decimal that parses back to the same number of dtype."""
    return repr(float(dtype(v)))


def _model_bytes(onnx_path):
    """The serialized model of an .onnx or .onnx.gz file."""
    if str(onnx_path).endswith(".gz"):
        with gzip.open(onnx_path, "rb") as stream:
            return stream.read()
    with open(onnx_path, "rb") as stream:
        return stream.read()


@functools.lru_cache(maxsize=2)
def _session_v1(onnx_path):
    """The scoring's 1.0 session: 12 intra and inter threads, no CPU memory arena."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 12
    options.inter_op_num_threads = 12
    options.enable_cpu_mem_arena = False
    return ort.InferenceSession(
        _model_bytes(onnx_path), options, providers=["CPUExecutionProvider"]
    )


@functools.lru_cache(maxsize=2)
def _session_v2(onnx_path):
    """The scoring's 2.0 session: the default threads, no CPU memory arena."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.enable_cpu_mem_arena = False
    return ort.InferenceSession(
        _model_bytes(onnx_path), options, providers=["CPUExecutionProvider"]
    )


@functools.lru_cache(maxsize=2)
def _session_unoptimized(onnx_path):
    """The scoring's 1.0 session without graph optimizations (no fused kernels): another rounding
    of the same network, as another CPU or onnxruntime build may give."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 12
    options.inter_op_num_threads = 12
    options.enable_cpu_mem_arena = False
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(
        _model_bytes(onnx_path), options, providers=["CPUExecutionProvider"]
    )


def avx2_replay(onnx_path, network=None):
    """The AVX2 replay (cora.nn.quantized_replay) of an int8-quantized graph, made once per file,
    or None: a graph without quantized operations (no cost: the OnnxNetwork's nodes, else the
    file, are read for their types), one whose products are exact on AVX2, or one the replay
    cannot emulate."""
    from .quantized_replay import QUANTIZED_OPS

    if network is not None and not any(node[0] in QUANTIZED_OPS for node in network.nodes):
        return None
    return _avx2_replay_of(str(onnx_path))


@functools.lru_cache(maxsize=2)
def _avx2_replay_of(onnx_path):
    """Avx2Replay.of of the file, None where it cannot emulate the graph (or fails on it)."""
    from .quantized_replay import Avx2Replay

    try:
        return Avx2Replay.of(onnx_path)
    except Exception:  # noqa: BLE001  a graph it cannot emulate or optimize: the other replays
        return None


def _avx2_slack(rows, scale, need, exact):
    """The largest (r_i + need_i) / s_i of the AVX2 replay's rows, its own floor ROBUST_TAU s_i at
    least (the other replays' spread is no measure of it: a saturated sum moves an int8 network's
    output by many quantization steps); a row exact in the others and equal there needs none."""
    r = rows["avx2"]
    reference = rows.get("float64", rows["ort"])
    same = exact & (r == reference)
    return np.where(same, -math.inf, (r + np.maximum(need, ROBUST_TAU * scale)) / scale).max()


def _need(A, ys, rows):
    """(s, need, exact) of the rows of A y <= b in the replays ys with the values rows: s_i =
    max(1, |A_i| |y|) (the scoring's replay), need_i = max(ROBUST_TAU s_i, ROBUST_SPREAD
    spread_i), and whether a row has one value in all replays (exact, then no margin needed);
    the AVX2 replay apart (_avx2_slack)."""
    scale = np.maximum(1.0, np.abs(A) @ np.abs(ys["ort"]))
    exact = np.ones(len(scale), dtype=bool)
    spread = np.zeros(len(scale))
    reference = rows.get("float64", rows["ort"])
    for name, r in rows.items():
        if name == "avx2":
            continue
        spread = np.maximum(spread, np.abs(r - reference))
        exact &= r == reference
    exact &= reference <= 0.0
    return scale, np.maximum(ROBUST_TAU * scale, ROBUST_SPREAD * spread), exact


def _io_v1(onnx_path):
    """(input shape, output shape, input dtype) of the graph as the scoring's get_io_nodes."""
    import onnx

    model = onnx.load_model_from_string(_model_bytes(onnx_path))
    sess = _session_v1(onnx_path)
    graph = model.graph
    inp = [n for n in graph.input if n.name == sess.get_inputs()[0].name][0]
    out = [n for n in graph.output if n.name == sess.get_outputs()[0].name][0]
    def shape(v):
        return tuple(d.dim_value if d.dim_value != 0 else 1 for d in v.type.tensor_type.shape.dim)

    dtype = (
        np.float32
        if graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
        else np.float64
    )
    return shape(inp), shape(out), dtype


def _parse_v1(content):
    """The X and Y values of a 1.0 counterexample, as the scoring's get_ce_diff."""
    content = content.replace("\n", " ").strip()
    if len(content) < 2:
        return None
    if content[0] != "(" or content[-1] != ")":
        raise ValueError("not a parenthesized list")
    xs, ys = [], []
    for part in content[1:-1].split(")"):
        part = " ".join(part.split())
        if not part:
            continue
        if part[0] != "(":
            raise ValueError(f"bad entry {part[:40]}")
        name, num = part[1:].split(" ")
        target = xs if name.startswith("X_") else ys if name.startswith("Y_") else None
        if target is None or int(name[2:]) != len(target):
            raise ValueError(f"bad variable {name}")
        target.append(float(num))
    return xs, ys


def _check_v1(onnx_path, vnnlib_text, content):
    """The scoring's 1.0 replay (check_counterexample, get_ce_diff, is_specification_vio)."""
    from .vnnlib import parse_vnnlib

    try:
        parsed = _parse_v1(content)
    except ValueError as error:
        return MALFORMED_CE, str(error)
    if parsed is None:
        return NO_CE, "no counterexample"
    xs, _ = parsed
    in_shape, out_shape, dtype = _io_v1(onnx_path)
    x = np.array(xs, dtype=dtype)
    if x.size != math.prod(in_shape):
        return WRONG_SHAPE, f"cannot reshape input of size {x.size} to {in_shape}"
    sess = _session_v1(onnx_path)
    y = sess.run(None, {sess.get_inputs()[0].name: x.reshape(in_shape)})[0].flatten("C")
    prop = parse_vnnlib(vnnlib_text, math.prod(in_shape), math.prod(out_shape))
    for tol, result in ((0.0, CORRECT), (COUNTEREXAMPLE_ATOL, CORRECT_UP_TO_TOLERANCE)):
        if _violated_v1(prop, xs, tuple(y), dtype, tol):
            return result, f"the replayed output violates the property (input tolerance {tol})"
    return SPEC_NOT_VIOLATED, "the replayed output does not violate the property"


def _violated_v1(prop, xs, y, dtype, tol):
    """is_specification_vio: x (as the input dtype) in an interval, A y <= b for a polytope."""
    replay = np.asarray(xs, dtype=dtype).ravel(order="C")
    for case in prop.cases:
        # NumPy 2 compares a float32 element with a Python float in float32, as the scoring does
        if any(
            x < lo - tol or x > hi + tol
            for (lo, hi), x in zip(
                zip(case.lo.tolist(), case.hi.tolist(), strict=True), replay, strict=True
            )
        ):
            continue
        if any(np.all(A.dot(y) <= b + 0.0) for A, b in case.polytopes):
            return True
    return False


def _definitions(query):
    """The variables of a 2.0 query in assignment order: per network inputs, hidden, outputs."""
    return [d for net in query.networks for d in (*net.inputs, *net.hidden, *net.outputs)]


def _parse_v2(content, query):
    """The assignment of a 2.0 counterexample (VNN-LIB 2.0 section 5.3, as the scoring reads it)."""
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if lines and lines[0] == "sat":
        lines.pop(0)
    assignment, pos = {}, 0
    for d in _definitions(query):
        if pos >= len(lines):
            raise ValueError(f"missing assignment for {d.name}")
        match = ASSIGNMENT_HEADER.fullmatch(lines[pos])
        if not match:
            raise ValueError(f"invalid assignment header {lines[pos]!r}")
        pos += 1
        name, type_name, dims = match.groups()
        shape = [int(v) for v in dims.split(",")] if dims.strip() else []
        key = d.dtype.name
        if name != d.name or shape != list(d.shape):
            raise ValueError(f"expected {d.name} {list(d.shape)}, found {name} {shape}")
        if key not in DTYPES:
            raise NotImplementedError(f"unsupported type {d.dtype}")
        if type_name.lower() not in (TYPE_NAMES[key], "real"):
            raise ValueError(f"{name} has type {type_name}, expected {TYPE_NAMES[key]}")
        count = math.prod(shape)
        if pos + count > len(lines):
            raise ValueError(f"not enough values for {name}")
        assignment[name] = np.asarray(
            [float(v) for v in lines[pos : pos + count]], dtype=DTYPES[key]
        ).reshape(shape)
        pos += count
    if pos != len(lines):
        raise ValueError(f"unexpected content {lines[pos]!r}")
    return assignment


def _check_v2(onnx_path, vnnlib_text, content):
    """The scoring's 2.0 replay (validate_vnnlib2_counterexample): onnx_path one ONNX file, or the
    network field of several networks ("[('f', 'a.onnx'), ('g', 'b.onnx')]", or a dict)."""
    import vnnlib

    try:
        # exponents written positionally (as VNN-COMP's own 2.0 files), which the parser needs;
        # the interval lines of inputs apart, checked at once (each an assertion like the others)
        query, boxes = _query_v2(vnnlib_text)
        if any(net.hidden for net in query.networks):
            return UNSUPPORTED, "networks without hidden variables are supported"
        paths = model_paths(query, onnx_path)
        assignment = _parse_v2(content, query)
    except ValueError as error:
        return MALFORMED_CE, str(error)
    except (NotImplementedError, vnnlib.VNNLibException) as error:
        return UNSUPPORTED, str(error)
    # per network the inputs cast to the ONNX types, the outputs computed by onnxruntime
    inputs = set()
    for net in query.networks:
        sess = _session_v2(paths[net.name])
        feeds = {}
        for d, onnx_in in zip(net.inputs, sess.get_inputs(), strict=True):
            value = assignment[d.name].astype(ORT_DTYPES[onnx_in.type], copy=False)
            assignment[d.name] = value
            inputs.add(d.name)
            shape = onnx_in.shape
            if not (
                len(value.shape) == len(shape)
                and all(
                    not isinstance(o, int) or o <= 0 or o == v
                    for v, o in zip(value.shape, shape, strict=True)
                )
            ):
                value = value.reshape(shape)
            feeds[onnx_in.name] = value
        outs = sess.run([o.name for o in sess.get_outputs()][: len(net.outputs)], feeds)
        for d, out in zip(net.outputs, outs, strict=True):
            assignment[d.name] = np.asarray(out).reshape(d.shape)
    for tol, result in ((0.0, CORRECT), (COUNTEREXAMPLE_ATOL, CORRECT_UP_TO_TOLERANCE)):
        if _boxes_hold(boxes, assignment, tol) and all(
            _eval_bool(
                a.expr,
                assignment,
                tol if _variables(a.expr) and _variables(a.expr) <= inputs else 0.0,
            )
            for a in query.assertions
        ):
            return result, f"the replayed output violates the property (input tolerance {tol})"
    return SPEC_NOT_VIOLATED, "the replayed output does not violate the property"


def _query_v2(vnnlib_text):
    """(query, intervals) of a 2.0 text (cora.nn.vnnlib.parse_with_boxes, which parses it once: the
    load's parse of the property too)."""
    from .vnnlib import parse_with_boxes

    return parse_with_boxes(vnnlib_text)


def _boxes_hold(boxes, assignment, tol):
    """Whether every interval line holds on the inputs with the tolerance, as _eval_bool decides
    each (the variable's dtype against the Python float bound less the tolerance, which NumPy 2
    rounds to that dtype)."""
    for name, (flat, lower, upper) in boxes.items():
        value = assignment[name].reshape(-1)[flat]
        dtype = value.dtype if value.dtype.kind == "f" else np.float64
        if not (np.all(value >= (lower - tol).astype(dtype))
                and np.all(value <= (upper + tol).astype(dtype))):
            return False
    return True


def model_paths(query, onnx_path):
    """{network name: ONNX path} of a 2.0 query, as the scoring's _network_model_paths: one path
    for the one network that no equal-to names, or the network field of named paths (a literal
    list of pairs or a dict); an equal-to network without a path takes the one it equals."""
    from .joint_network import parse_network_field

    if isinstance(onnx_path, dict):
        pairs = list(onnx_path.items())
    else:
        pairs = parse_network_field(onnx_path)
    declared = {net.name for net in query.networks}
    explicit = {}
    if pairs[0][0] is None:
        roots = [net.name for net in query.networks if not net.equal_to]
        if len(roots) != 1:
            raise ValueError("a single ONNX path can only be used with one network")
        explicit[roots[0]] = pairs[0][1]
    else:
        for name, path in pairs:
            if name not in declared:
                raise ValueError(f"an ONNX model for the undeclared network {name}")
            if name in explicit:
                raise ValueError(f"several ONNX models for the network {name}")
            explicit[name] = path
    paths = {}
    for net in query.networks:
        if net.name in explicit:
            paths[net.name] = explicit[net.name]
        elif net.equal_to and net.equal_to in paths:
            paths[net.name] = paths[net.equal_to]
        else:
            raise ValueError(f"no ONNX model for the network {net.name}")
    return paths


def _eval_arith(e, assignment):
    """An arithmetic expression on the assignment, in the variables' dtypes."""
    kind = type(e).__name__
    if kind == "Var":
        return assignment[e.name][tuple(e.indices)]
    if kind in ("Float", "Int", "IntExpr"):
        return e.value
    if kind == "Literal":
        return float(e.lexeme)
    if kind == "Negate":
        return -_eval_arith(e.expr, assignment)
    if kind == "Plus":
        return sum(_eval_arith(a, assignment) for a in e.args)
    if kind == "Minus":
        return _eval_arith(e.head, assignment) - sum(_eval_arith(a, assignment) for a in e.rest)
    if kind == "Multiply":
        return math.prod(_eval_arith(a, assignment) for a in e.args)
    raise NotImplementedError(f"unsupported expression {kind}")


def _eval_bool(e, assignment, tol):
    """A Boolean expression on the assignment with the tolerance tol (the scoring's)."""
    kind = type(e).__name__
    if kind == "And":
        return all(_eval_bool(a, assignment, tol) for a in e.args)
    if kind == "Or":
        return any(_eval_bool(a, assignment, tol) for a in e.args)
    lhs, rhs = _eval_arith(e.lhs, assignment), _eval_arith(e.rhs, assignment)
    compare = {
        "GreaterThan": lambda: lhs > rhs - tol,
        "LessThan": lambda: lhs < rhs + tol,
        "GreaterEqual": lambda: lhs >= rhs - tol,
        "LessEqual": lambda: lhs <= rhs + tol,
        "Equal": lambda: abs(lhs - rhs) <= tol,
        "NotEqual": lambda: abs(lhs - rhs) > tol,
    }
    return bool(compare[kind]())


def _variables(e):
    """The names of the variables of an expression."""
    if type(e).__name__ == "Var":
        return {e.name}
    out = set()
    for attr in ("expr", "lhs", "rhs", "head"):
        if hasattr(e, attr):
            out |= _variables(getattr(e, attr))
    for attr in ("args", "rest"):
        for child in getattr(e, attr, ()):
            out |= _variables(child)
    return out

# ----------------------------------------  END OF CODE  ----------------------------------------- #
