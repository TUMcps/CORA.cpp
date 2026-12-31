"""verify - a VNN-COMP instance into the C++ verifier: the network, the property, the CE check

The front end of cora.nn.NeuralNetwork.verify (in C++: docs/nn_verification.md). An
instance is an ONNX network and a VNN-LIB property, loaded once: the network lowered to the dense
layers of a cora.nn.NeuralNetwork (cora.nn.onnx_network), the property's input intervals and unsafe
polytopes stacked (cora.nn.vnnlib), and the scoring's counterexample check, which C++ calls back for
every candidate (onnxruntime on the float32 point, then VNN-COMP's own check of the written
counterexample, then its robust check, cora.nn.counterexample.RobustWitness, which may repair it). A
network that C++ cannot take is "unknown" at once, with the reason, and its property is not read.
The options are cora.nn.NnVerifyOptions; cora.nn.vnncomp_options(category) gives the preset. A
VNN-LIB 2.0 property of several networks (the network field "[('f', 'a.onnx'), ('g', 'b.onnx')]") or
of related inputs is verified on one joint network (cora.nn.joint_network), its counterexample
checked on the original networks and property; a 2.0 property that is no union of output polytopes
(products, inputs compared with outputs) by the branch and bound of cora.nn.nonlinear_property.

Syntax:
          instance = load(onnx_path, vnnlib_path)
          instance = load(onnx_path, vnnlib_path, backend)
          instance = load(onnx_path, vnnlib_path, backend, device)
          result = verify(instance, timeout)
          result = verify(instance, timeout, options)

Inputs:
          onnx_path - the ONNX file of the network; for a property of several networks the text of
            its network field, "[('f', 'a.onnx'), ('g', 'b.onnx')]"
          vnnlib_path - the VNN-LIB file of the property
          backend - the Tensor backend of the verifier's network:
            "eigen" (default)   numpy weights
            "torch"             weights on device
            "auto"              the faster of the two for the network (choose_backend)
          device - the device of the network's weights (default "cpu")
          instance - an instance loaded once
          timeout - the time budget in seconds
          options - the cora.nn.NnVerifyOptions (optional, default NnVerifyOptions(), e.g. the
            preset cora.nn.vnncomp_options("acasxu_2023"))

Outputs:
          instance - the network lowered to cora.nn.NeuralNetwork (None with the reason if C++
            cannot take it), the property and the files for the counterexample check
          result - the verdict, result.status, with the counterexample (result.x, result.y,
            result.counterexample) for "sat" and the statistics result.stats

See also: cora.nn.onnx_network, cora.nn.vnnlib, cora.nn.counterexample, cora.nn.joint_network,
          cora.nn.nonlinear_property, docs/nn_verification.md
"""

# Authors:       Claude Opus 5.5
# Written:       21-November-2026
# Last update:   14-December-2026 (the network as one list of steps, built with cora_layers)
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from . import counterexample
from .joint_network import InputMap, joint_layers, parse_network_field
from .onnx_network import OnnxNetwork, cora_layers
from .vnnlib import VERSION_2, Case, Property, parse_vnnlib, positional, read_text


@dataclass
class VerifyResult:
    """The verdict and, for sat, the counterexample (rows x, y) with its text; stats for the CSV;
    fallbacks: the methods that others replaced (dicts: replaced, by, why, count)."""

    status: str
    x: object = None
    y: object = None
    counterexample: str = ""
    stats: dict = field(default_factory=dict)
    fallbacks: list = field(default_factory=list)

    @property
    def trusted(self):
        """The own bounding (cora.nn.register_bounding) whose "unsat" this is: nothing checks it.
        Empty if the library decided."""
        return self.stats.get("trusted", "") if self.status == "unsat" else ""

    def __bool__(self):
        raise ValueError('a result has no truth value: ask r.status == "unsat" (verified), "sat" '
                         '(a counterexample) or "unknown"')


@dataclass
class Instance:
    """An instance loaded once: the cora.nn.NeuralNetwork (None, with why, if C++ cannot take the
    graph; then the property is not read), the property and its text, the ONNX file for the
    counterexample check, and the Tensor backend of the network."""

    onnx_path: str
    network: object
    why: str
    prop: object
    vnnlib_text: str
    backend: str = "eigen"
    parts: list = None  # [(network, case indices)] of a property folded in groups of cases
    merged_relu_pairs: int = 0  # the ReLU pairs folded into linear maps (OnnxNetwork.layers)
    joint: object = None  # the _Joint of a property of several networks or related inputs
    nonlinear: object = None  # (NonlinearProperty, steps) beyond output polytopes
    onnx_net: object = None  # the OnnxNetwork of the file, for the robust counterexample check
    folded: bool = False  # the property fixes inputs that the network was folded on
    lowered: dict = None  # a folded property's lowerings by group (its cases' tuple, None: all)


def load(onnx_path, vnnlib_path, backend="eigen", device="cpu"):
    """The instance of the files; the network and the property are read once. backend: the Tensor
    backend of the verifier's network, "eigen" (numpy weights), "torch" (on device) or "auto"
    (choose_backend). For another one: load and verify within its scope, cora.backend("lean")."""
    import cora

    if backend not in ("eigen", "torch", "auto"):
        raise ValueError(f'nn_verify: the backend is "eigen", "torch" or "auto", not "{backend}"; '
                         'for another one use its scope, as in with cora.backend("lean")')
    if len(parse_network_field(onnx_path)) > 1:
        # several networks (VNN-LIB 2.0's equal-to and isomorphic-to pairs): one joint network
        return _load_joint(onnx_path, read_text(vnnlib_path), backend, device)
    # the network first: one the C++ verifier cannot take is unknown without reading the property
    try:
        net = OnnxNetwork.load(onnx_path)
    except (ValueError, NotImplementedError) as error:  # no model (text), an operator it cannot run
        return Instance(str(onnx_path), None, str(error), None, "")
    lowered, why = net.layers(drop_output_softmax=True)
    groups, folded = [(None, net, lowered)], None
    if not lowered and any(r in why for r in FOLDABLE):
        # unless the property fixes inputs whose values make the graph lower (nn4sys' masks), in
        # all its cases at once or in groups of cases
        folded = _folded(net, vnnlib_path)
        groups = folded or groups
    if not groups[0][2]:
        return _unbuilt(onnx_path, net, why, vnnlib_path)
    if backend == "auto":
        backend = choose_backend(groups[0][2], device)
    convert = (lambda t: t.to(device)) if backend == "torch" else (lambda t: t.numpy())

    def build(steps):
        # the C++ network of the steps, their tensors moved, or None and why it refuses a layer
        try:
            return cora.nn.NeuralNetwork(cora_layers(steps, convert)), ""
        except (ValueError, TypeError, RuntimeError, NotImplementedError) as error:
            return None, f"the C++ network refuses a layer: {error}"

    def make(part, lowered, network=None):
        # the part's C++ network (or the one built), the output Softmax as exp and 1 / sum for a
        # property of the probabilities themselves
        network, why = build(lowered) if network is None else (network, "")
        if network is not None and part.dropped_softmax and not _compares_outputs(prop):
            lowered, why = part.layers()
            network, why = build(lowered) if lowered else (None, why)
        return network, why

    # groups whose networks together are large (mscn_2048d_dual's ten of 1 to 1.6 GB): the first
    # network now, each other one when it is verified (_LazyPart), so one at a time takes memory
    lazy = len(groups) > 1 and sum(_lowered_bytes(g[2]) for g in groups) > LAZY_PARTS_BYTES
    text, prop, parts = "", None, []
    for cases, part, lowered in groups:
        if lazy and parts:
            parts.append((_LazyPart(make, part, lowered), cases))
            continue
        network, why = build(lowered)
        if network is not None and prop is None:
            text = read_text(vnnlib_path)
            try:
                prop = parse_vnnlib(text, net.num_inputs, net.num_outputs)
            except NotImplementedError as error:
                # no union of output polytopes: the branch and bound of the nonlinear property
                return _load_nonlinear(onnx_path, part, text, error)
            if any(c.relations for c in prop.cases):
                # input constraints that relate inputs: the network behind their InputMap
                return _load_joint(str(onnx_path), text, backend, device)
        if network is not None:
            network, why = make(part, lowered, network)
        if network is None:
            return _unbuilt(onnx_path, net, why, vnnlib_path)
        parts.append((network, cases))
    # a folded property's lowerings, for the rounding bound of its parts (options.folded_rounding)
    lowered = {None if c is None else tuple(c): low for c, _, low in folded} if folded else None
    return Instance(str(onnx_path), parts[0][0], "", prop, text, backend,
                    parts if len(parts) > 1 else None, getattr(net, "merged_relu_pairs", 0),
                    onnx_net=net, folded=bool(folded), lowered=lowered)


def choose_backend(steps, device="cpu"):
    """The faster Tensor backend of a lowered network (its steps, OnnxNetwork.layers), as measured
    on the dev sets: torch for a network with a convolution (its GEMMs about twice Eigen's at
    CORACPP_NATIVE=OFF), with a product (lsnc_relu's graph: 1.7 times the intervals per second) or
    on a GPU, eigen for the other dense networks; eigen if the module has no torch."""
    import cora

    if not cora.has_torch:
        return "eigen"
    if device.startswith("cuda"):
        return "torch"
    conv = any(isinstance(la, dict) and ("conv2d" in la or "conv_transpose2d" in la)
               for la in steps)
    product = any(isinstance(step, str) and step == "product" for step in steps)
    return "torch" if conv or product else "eigen"


def verify(instance, timeout, options=None):
    """The verdict on the instance within timeout seconds, by the C++ verifier."""
    import cora

    if instance.network is None:
        if instance.prop is not None:
            # a network C++ cannot take, its property read: the attack on the ONNX model
            return _verify_onnx(instance, timeout)
        return VerifyResult("unknown", stats={"bounding": f"none ({instance.why})"})
    if instance.nonlinear is not None:
        return _verify_nonlinear(instance, timeout)
    options = options or cora.nn.NnVerifyOptions()
    changes = {}
    parts = instance.parts
    if parts is None and instance.folded and options.fold_one_group:
        parts = [(instance.network, None)]  # one group: a folded property as well
    if parts:
        # a folded property (mscn): many small intervals, each cheap (FOLDED_PARTS; FOLDED_BOUNDING
        # if options.folded_bounding), an input generator only for as many inputs as a case
        # leaves free (mscn: 1 to 3 of 308)
        free = max(int(np.count_nonzero(c.hi > c.lo)) for c in instance.prop.cases)
        changes["num_init_gens"] = min(options.num_init_gens, float(max(free, 1)))
        changes["num_approx_err"] = min(options.num_approx_err, FOLDED_PARTS["num_approx_err"])
        changes["mini_batch_size"] = max(options.mini_batch_size, FOLDED_PARTS["mini_batch_size"])
        margin = min(options.verified_margin, options.folded_margin)
        if margin < options.verified_margin:
            # a thinner margin than the float32 search's buffer: the search in float64, unless the
            # options set its dtype
            changes["verified_margin"] = margin
            changes["dtype"] = options.dtype or "float64"
        if options.folded_bounding:
            changes.update(FOLDED_BOUNDING)
    before = {name: getattr(options, name) for name in changes}
    for name, value in changes.items():
        setattr(options, name, value)
    try:
        status, stats, x, y, fallbacks = _verify_parts(instance, parts, timeout, options)
    finally:
        for name, value in before.items():
            setattr(options, name, value)
    if instance.merged_relu_pairs:
        stats["merged_relu_pairs"] = instance.merged_relu_pairs
    changed = {name: value for name, value in changes.items() if value != before[name]}
    if changed:
        # a folded property's own options
        fallbacks.insert(0, {
            "replaced": ", ".join(f"{name}={before[name]}" for name in changed),
            "by": ", ".join(f"{name}={value}" for name, value in changed.items()),
            "why": "a property with fixed inputs", "count": 1})
    if status != "sat":
        return VerifyResult(status, stats=stats, fallbacks=fallbacks)
    if instance.joint is not None:
        # the counterexample that the joint confirm check took, in the original inputs
        x, y, text = instance.joint.found
        return VerifyResult("sat", x, y, text, stats, fallbacks)
    x, y = np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32)
    text = counterexample.write_counterexample(x, y, instance.prop)
    return VerifyResult("sat", x, y, text, stats, fallbacks)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #


def _verify_parts(instance, parts, timeout, options):
    """(status, stats, x, y, fallbacks) of C++'s verify on each part of the instance: the parts of
    fewer cases first, each an equal share of the time left (the time an easy part leaves goes to
    the later, larger ones), then (options.parts_second_round) the parts left open once more in the
    time that is left; sat as soon as one part is, unsat only if every part is."""
    confirm = _JointConfirm(instance) if instance.joint is not None else _Confirm(instance)
    parts = sorted(parts or [(instance.network, None)],
                   key=lambda p: 0 if p[1] is None else len(p[1]))
    deadline = time.monotonic() + timeout
    confirm.deadline, confirm.timeout = deadline, timeout
    stats, note, x, y, unsat, fallbacks = {}, "", None, None, 0, []
    queue, retried = list(parts), len(parts) > 1 and options.parts_second_round
    for rnd in range(2 if retried else 1):
        left = []
        for k, (network, cases) in enumerate(queue):
            built = network
            if isinstance(network, _LazyPart):
                # built now, released after its verify (the next one reuses the memory)
                built, why = network.build()
                if built is None:
                    note = why
                    _join_fallbacks(fallbacks, [{"replaced": "the bounding of a part",
                                                 "by": "no verdict", "why": why, "count": 1}])
                    continue
            share = max(0.0, deadline - time.monotonic()) / (len(queue) - k)
            margin = options.verified_margin
            if options.folded_rounding and instance.lowered:
                # the part's margin above the float64 rounding of its bounds' chains of products
                key = None if cases is None else tuple(cases)
                rounding = _group_rounding(instance.prop, cases, instance.lowered[key],
                                           _rounding_device(instance))
                options.verified_margin = margin + ROUNDING_CHAINS * rounding
                stats["rounding_margin"] = max(stats.get("rounding_margin", 0.0),
                                               options.verified_margin)
            try:
                out = _verify_cases(instance.prop, built, cases, share, options, confirm)
            finally:
                options.verified_margin = margin
            built = None
            for key, value in out["stats"].items():
                stats[key] = _joined(key, stats.get(key), value)
            note = out["note"] or note
            if out.get("trusted"):
                stats["trusted"] = out["trusted"]
            _join_fallbacks(fallbacks, out["fallbacks"])
            if out["status"] == "sat":
                x, y = out["x"], out["y"]
                # a witness that the robust check repaired: the repaired point and its output
                repaired = getattr(confirm, "repaired", {})
                key = np.asarray(x, dtype=np.float32).tobytes()
                if key in repaired:
                    x, y = repaired[key]
                left = None
                break
            if out["status"] == "unsat":
                unsat += 1
            elif out["status"] == "unknown" and rnd == 0:
                left.append((network, cases))
        if not retried or not left or deadline - time.monotonic() < MIN_RETRY_SECONDS:
            break
        # the parts left open by their share: once more, each an equal share of the time left
        stats["parts_retried"] = len(left)
        queue = left
    status = "sat" if x is not None else "unsat" if unsat == len(parts) else "unknown"
    stats["bounding"] = f"none ({note})" if note else options.bounding_method
    for key, value in getattr(confirm, "stats", {}).items():
        if value:
            stats[key] = round(value, 3) if isinstance(value, float) else value
    if len(parts) > 1:
        stats["parts"], stats["parts_unsat"] = len(parts), unsat
    return status, stats, x, y, fallbacks


def _join_fallbacks(fallbacks, more):
    """Adds the fallbacks of one more part to those so far, the counts of equal ones summed."""
    for one in more:
        for known in fallbacks:
            if all(known[key] == one[key] for key in ("replaced", "by", "why")):
                known["count"] += one["count"]
                break
        else:
            fallbacks.append(dict(one))


def _joined(key, before, value):
    """A statistic of the parts so far and of one more: the least margin, the largest peak or
    budget or batch, else the sum of counts and seconds."""
    numbers = isinstance(value, (int, float)) and isinstance(before, (int, float))
    if before is None or not numbers:
        return value
    if "margin" in key:
        return min(before, value)
    if any(word in key for word in ("peak", "budget", "batch")):
        return max(before, value)
    return before + value


def _verify_cases(prop, network, cases, timeout, options, confirm):
    """C++'s verify of the network on the property's cases (all of them for None)."""
    if cases is not None:
        prop = Property(prop.version, prop.num_inputs, prop.num_outputs,
                        [prop.cases[k] for k in cases], prop.source)
    case, A, b = prop.stacked()
    lo = np.stack([c.lo for c in prop.cases])
    hi = np.stack([c.hi for c in prop.cases])
    return network.verify(lo, hi, [int(k) for k in case], A, b, timeout, options, confirm)


FOLDABLE = ("of two values", "Div by a value")  # refusals that fixed inputs may lift
LAZY_PARTS_BYTES = 2**31  # the folded groups' layers beyond which each is built when verified
# a folded property: input generators for its free inputs only, 10 error slots per layer, batches
# of up to 4096 intervals, verified_margin at most options.folded_margin (then the search in
# float64); options.folded_bounding (nn4sys' preset): the zonotope without slots under CROWN's
# backward bound, 8 pieces per split, 3 refinement passes (docs/nn_verification.md, "Fixed inputs")
FOLDED_PARTS = {"num_approx_err": 10, "mini_batch_size": 4096}
FOLDED_BOUNDING = {"bounding_method": "zonotope-alpha", "backward_bound": True,
                   "num_approx_err": 0, "alpha_iterations": 0, "num_splits": 8,
                   "refinement_max_iter": 3}
MAGNITUDE_SLACK = 1e-9  # the widening of the rounding bound's magnitudes (computed rounded)
ROUNDING_CHUNK = 1024  # cases per pass of the rounding bound (its magnitudes are (n, chunk))
ROUNDING_CHAINS = 8  # the bound's chains of float64 products through the net (forward, refinement,
# backward), each rounded at most by _rounding's bound (docs/nn_verification.md, "Fixed inputs")
MIN_RETRY_SECONDS = 2.0  # the time left at least for a second round of the open parts
MAX_FOLD_GROUPS = 32  # groups of cases folded apart at most (mscn: 10 to 12 masks, 0.7 s each)


def _folded(net, vnnlib_path):
    """The groups [(case indices or None for all, the network with the inputs that the group's
    cases fix to the same values as constants, its lowering)] when each lowers; else None. Each
    network agrees with net on every interval of its cases. All cases form one group when that
    lowers; else the cases go in groups by their values of the inputs that make the products linear
    (OnnxNetwork.product_inputs: nn4sys' mscn masks), at most MAX_FOLD_GROUPS."""
    try:
        prop = parse_vnnlib(read_text(vnnlib_path), net.num_inputs, net.num_outputs)
    except (ValueError, NotImplementedError):
        return None
    lo = np.stack([c.lo for c in prop.cases])
    hi = np.stack([c.hi for c in prop.cases])

    def fold(cases):
        # the inputs fixed to one value in all the cases as constants, on the hull of the cases'
        # intervals
        lo_k, hi_k = lo[cases], hi[cases]
        fixed = (lo_k == hi_k).all(0) & (lo_k == lo_k[0]).all(0)
        if not fixed.any():
            return None, None
        low = np.where(fixed, lo_k[0], lo_k.min(0))
        high = np.where(fixed, hi_k[0], hi_k.max(0))
        folded = net.fold_fixed_inputs(low, high)
        lowered, _ = folded.layers(drop_output_softmax=True)
        return folded, lowered

    every = np.arange(len(prop.cases))
    folded, lowered = fold(every)
    if lowered:
        return [(None, folded, lowered)]
    key = [i for i in net.product_inputs() if (lo[:, i] == hi[:, i]).all()]
    if not key:
        return None
    groups = {}
    for k, values in enumerate(lo[:, key]):
        groups.setdefault(values.tobytes(), []).append(k)
    if not 1 < len(groups) <= MAX_FOLD_GROUPS:
        return None
    out = []
    for cases in groups.values():
        folded, lowered = fold(np.array(cases))
        if not lowered:
            return None
        out.append((cases, folded, lowered))
    return out


def _group_rounding(prop, cases, lowered, device="cpu"):
    """_rounding of a folded group's lowered network, the largest over its cases' intervals."""
    picked = prop.cases if cases is None else [prop.cases[k] for k in cases]
    worst = 0.0
    for k in range(0, len(picked), ROUNDING_CHUNK):
        chunk = picked[k:k + ROUNDING_CHUNK]
        lo = torch.as_tensor(np.stack([c.lo for c in chunk], 1), dtype=torch.float64)
        hi = torch.as_tensor(np.stack([c.hi for c in chunk], 1), dtype=torch.float64)
        worst = max(worst, _rounding(lowered, lo.to(device), hi.to(device)))
    return worst


def _rounding_device(instance):
    """The device of the rounding bound's passes: a CUDA device for a torch instance if any."""
    return "cuda" if instance.backend == "torch" and torch.cuda.is_available() else "cpu"


def _rounding(lowered, lo, hi):
    """A bound of the float64 rounding of one evaluation of the lowered network (its steps,
    OnnxNetwork.layers) on the intervals [lo, hi] (n, B), the largest over them: per layer the
    interval [c - r, c + r] of its values (magnitudes m = |c| + r, widened by MAGNITUDE_SLACK) and
    the error e, e' = |W| e + gamma_(K+2) (|W| m + |b|) (Higham's bound of a sum of K products and a
    bias), the residuals' sum rounded once more, an activation's line on rounded bounds twice its
    Lipschitz constant times e plus its own rounding; inf for a layer of another kind."""
    lo = torch.as_tensor(lo, dtype=torch.float64)
    hi = torch.as_tensor(hi, dtype=torch.float64, device=lo.device)
    values = []  # per linear layer (c, r, e), after its activation

    def read(source):
        # a source's center, radius and error (-1: the input interval, exact)
        if source < 0:
            return (lo + hi) / 2, (hi - lo) / 2, torch.zeros_like(lo)
        return values[source]

    for step in lowered:
        if isinstance(step, str):
            if step not in ("relu", "sigmoid"):
                return float("inf")
            # the activation on the interval (monotone), its line's error on rounded bounds
            c, r, e = values[-1]
            f = torch.relu if step == "relu" else torch.sigmoid
            low, up = f(c - r), f(c + r)
            c, r = (low + up) / 2, (up - low) / 2
            e = 2.0 * (0.25 if step == "sigmoid" else 1.0) * e + _gamma64(4) * _magnitude(c, r)
            values[-1] = (c, r, e)
            continue
        if not isinstance(step, dict):
            return float("inf")
        out = _map_rounding(step, *read(step.get("source", len(values) - 1)))
        if out is None:
            return float("inf")
        c, r, e = out
        for res in step.get("residuals", ()):
            more = _map_rounding(res["map"], *read(res["source"]))
            if more is None:
                return float("inf")
            c, r, e = c + more[0], r + more[1], e + more[2]
        if step.get("residuals"):
            e = e + _gamma64(len(step["residuals"]) + 1) * _magnitude(c, r)
        values.append((c, r, e))
    return float(values[-1][2].max()) if values else 0.0


def _magnitude(c, r):
    """The largest magnitude of [c - r, c + r], widened for the rounding of c and r."""
    return (c.abs() + r) * (1.0 + MAGNITUDE_SLACK) + MAGNITUDE_SLACK


def _map_rounding(layer, c, r, e):
    """(center, radius, error) of one map (a dense pair, a layer's dict or None: the identity) of
    the values [c - r, c + r] with errors e; None for a map of another kind."""
    if layer is None:
        return c, r, e
    if not isinstance(layer, dict):
        layer = {"W": layer[0], "bias": layer[1]}
    bias = layer.get("bias")
    dev = c.device
    bias = torch.zeros(1, 1, dtype=torch.float64, device=dev) if bias is None else \
        bias.to(dev, torch.float64).reshape(-1, 1)
    m = _magnitude(c, r)
    if "gather" in layer:
        index = torch.as_tensor(layer["gather"], device=dev)
        scale = layer.get("scale")
        scale = torch.ones(len(index), 1, dtype=torch.float64, device=dev) if scale is None else \
            scale.to(dev, torch.float64).reshape(-1, 1)
        pick, valid = index.clamp(min=0), (index >= 0).reshape(-1, 1)

        def take(v):
            return torch.where(valid, v[pick], 0.0)

        co, ro = scale * take(c) + bias, scale.abs() * take(r)
        return co, ro, scale.abs() * take(e) + _gamma64(2) * (scale.abs() * take(m) + bias.abs())
    if "W" in layer:
        w = layer["W"].to(dev, torch.float64)
        wa = w.abs()
        return (w @ c + bias, wa @ r,
                wa @ e + _gamma64(w.shape[1] + 2) * (wa @ m + bias.abs()))
    if "conv2d" in layer:
        k = layer["conv2d"].to(dev, torch.float64)
        shape, groups = layer["input"], layer.get("groups", 1)
        top, left, bottom, right = layer["pads"]

        def conv(v, kernel):
            # the columns (n, B) as a batch of images (B, C, H, W), the output's columns
            img = v.T.reshape(-1, *shape)
            img = torch.nn.functional.pad(img, (left, right, top, bottom))
            out = torch.nn.functional.conv2d(img, kernel, stride=layer["stride"],
                                             dilation=layer["dilation"], groups=groups)
            return out.reshape(out.shape[0], -1).T

        ka = k.abs()
        return (conv(c, k) + bias, conv(r, ka),
                conv(e, ka) + _gamma64(k[0].numel() + 2) * (conv(m, ka) + bias.abs()))
    return None


def _gamma64(k):
    """gamma_k of float64: k u / (1 - k u), u = 2^-53 (Higham)."""
    u = 2.0**-53
    return k * u / (1.0 - k * u)


def _unbuilt(onnx_path, net, why, vnnlib_path):
    """The instance of a network that the C++ verifier cannot take (why): no network, the
    property read for the attack on the ONNX model (cora.nn.onnx_attack); one that does not parse as
    intervals and output polytopes, or that relates inputs, leaves it unread (unknown at once)."""
    try:
        text = read_text(vnnlib_path)
        prop = parse_vnnlib(text, net.num_inputs, net.num_outputs)
    except Exception:  # noqa: BLE001  any property the attack cannot take: unknown, as before
        return Instance(str(onnx_path), None, why, None, "")
    if any(c.relations for c in prop.cases):
        return Instance(str(onnx_path), None, why, None, "")
    return Instance(str(onnx_path), None, why, prop, text, onnx_net=net)


def _verify_onnx(instance, timeout):
    """The attack on the ONNX model (cora.nn.onnx_attack) of an instance without a C++ network: sat
    with a point that the scoring's check and the robust check take, else unknown."""
    from .onnx_attack import OnnxAttack

    start = time.monotonic()
    confirm = _Confirm(instance)
    confirm.deadline, confirm.timeout = start + timeout, timeout
    attack = OnnxAttack(instance.onnx_path, instance.prop, instance.onnx_net)
    x, y, stats = attack.run(start + timeout, confirm)
    stats = dict(stats, bounding=f"none ({instance.why})",
                 attack_seconds=time.monotonic() - start)
    for key, value in getattr(confirm, "stats", {}).items():
        if value:
            stats[key] = round(value, 3) if isinstance(value, float) else value
    fallbacks = [{"replaced": "the bounding and the attack of the options", "why": instance.why,
                  "by": "the attack on the ONNX model, then intervals on integer cells",
                  "count": 1}]
    if x is None:
        # a property of integer cells only (cora.nn.onnx_attack.IntegerCells): unsat if the
        # enclosures of the graph (cora.nn.onnx_intervals) keep every cell out of the unsafe set
        status = _prove_cells(instance, start + timeout, stats)
        stats["attack_seconds"] = time.monotonic() - start
        return VerifyResult(status, stats=stats, fallbacks=fallbacks)
    # a witness that the robust check repaired: the repaired point and its output
    x, y = getattr(confirm, "repaired", {}).get(np.asarray(x, dtype=np.float32).tobytes(), (x, y))
    x, y = np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32)
    return VerifyResult("sat", x, y, counterexample.write_counterexample(x, y, instance.prop),
                        stats, fallbacks)


def _prove_cells(instance, deadline, stats):
    """unsat if every case of the instance is a set of integer cells and the interval enclosure
    of the graph (in float64) excludes each cell's intervals from the unsafe set, else unknown."""
    import torch

    from .onnx_attack import MAX_CELLS, IntegerCells
    from .onnx_intervals import OnnxIntervals

    cells = [IntegerCells.of(instance.onnx_net, case) for case in instance.prop.cases]
    if not cells or any(c is None or c.count > MAX_CELLS for c in cells):
        return "unknown"
    start = time.monotonic()
    try:
        intervals = OnnxIntervals.load(instance.onnx_path)
    except (ValueError, NotImplementedError):
        return "unknown"
    proven = all(c.excluded(intervals, deadline, torch.get_num_threads()) is True for c in cells)
    stats["cells_proof_seconds"] = time.monotonic() - start
    stats["cells"] = sum(c.count for c in cells)
    return "unsat" if proven else "unknown"


class _LazyPart:
    """A group of cases whose C++ network is built when it is verified (make(part, lowered):
    (network, why)), so that the groups' networks do not take the memory at once."""

    def __init__(self, make, part, lowered):
        self.make, self.part, self.lowered = make, part, lowered

    def build(self):
        """(network, why) of the group, as load builds the first one."""
        return self.make(self.part, self.lowered)


def _lowered_bytes(lowered):
    """The bytes of the tensors of a lowered network's steps (OnnxNetwork.layers), the residuals'
    maps too."""

    def one(layer):
        if layer is None:
            return 0
        if not isinstance(layer, dict):
            return sum(t.numel() * t.element_size() for t in layer)
        tensors = sum(v.numel() * v.element_size() for v in layer.values() if torch.is_tensor(v))
        return tensors + sum(one(r["map"]) for r in layer.get("residuals", ()))

    return sum(one(step) for step in lowered if not isinstance(step, str))


def _compares_outputs(prop):
    """Whether every row of the property is y_i - y_j <= 0 like (sum 0, offset 0, or padding)."""
    _, A, b = prop.stacked()
    real = np.isfinite(b)
    return bool(np.all(np.abs(A.sum(-1)[real]) == 0) and np.all(b[real] == 0))


class _Confirm:
    """The scoring's check of a candidate: onnxruntime's output of the float32 point, and the
    written counterexample CORRECT by VNN-COMP's checker; the output, or None."""

    def __init__(self, instance):
        self.instance = instance
        self.session = counterexample._session_v1(instance.onnx_path)
        # each input's name and shape (several: the flat point joins them in the graph's order)
        self.feeds = [(i.name, [d if isinstance(d, int) and d > 0 else 1 for d in i.shape])
                      for i in self.session.get_inputs()]
        self.deadline, self.timeout = None, 0.0  # the instance's (time.monotonic), its seconds
        self.repair_seconds = 0.0  # the time of the repairs so far
        self.robust = None  # the counterexample.RobustWitness, made at the first CORRECT point
        self.repaired = {}  # {float32 bytes of a candidate: (repaired x, its ORT y)}
        self.stats = {"robust_checks": 0, "robust_seconds": 0.0, "repairs": 0, "repaired": 0}

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        feeds, at = {}, 0
        for name, shape in self.feeds:
            size = int(np.prod(shape))
            feeds[name] = x[at : at + size].reshape(shape)
            at += size
        y = self.session.run(None, feeds)[0].reshape(-1)
        text = counterexample.write_counterexample(x, y, self.instance.prop)
        result, _ = counterexample.check_counterexample(
            self.instance.onnx_path, None, text, self.instance.vnnlib_text
        )
        if result != counterexample.CORRECT:
            return None
        return y.astype(np.float64) if self._robust(x) else None

    def _robust(self, x):
        """Whether the CORRECT point x passes the robust check (counterexample.RobustWitness), as
        written or after a short repair (then in self.repaired); a point that fails is dropped
        and the search goes on, the next CORRECT point checked the same way."""
        start = time.monotonic()
        stats = self.stats
        try:
            if self.robust is None:
                self.robust = counterexample.RobustWitness(
                    self.instance.onnx_path, self.instance.prop, self.instance.onnx_net)
            stats["robust_checks"] += 1
            try:
                verdict = self.robust.check(x)[2]
            except Exception as error:  # noqa: BLE001  a replay that fails: the scoring's check
                stats["robust_error"] = f"{type(error).__name__}: {error}"[:200]
                return True
            if verdict["robust"]:
                return True
            # a quick push deeper from x within a small share of the time left and of the
            # instance's time (all repairs), then the search again
            left = max(self.deadline - start, 0.0) if self.deadline is not None else 0.0
            budget = min(counterexample.REPAIR_SHARE * left,
                         counterexample.REPAIR_SHARE * self.timeout - self.repair_seconds)
            if budget <= 0.0:
                return False
            stats["repairs"] += 1
            try:
                found = self.robust.repair(x, start + budget)
            except (RuntimeError, ValueError, NotImplementedError, TypeError):
                found = None  # a graph that the float64 network cannot run: the search again
            self.repair_seconds += time.monotonic() - start
            if found is None:
                return False
            xr, yr, _ = found
            text = counterexample.write_counterexample(xr, yr, self.instance.prop)
            result, _ = counterexample.check_counterexample(
                self.instance.onnx_path, None, text, self.instance.vnnlib_text)
            if result != counterexample.CORRECT:
                return False
            stats["repaired"] += 1
            self.repaired[x.tobytes()] = (xr.astype(np.float32), yr)
            return True
        finally:
            stats["robust_seconds"] += time.monotonic() - start


# Several networks ------------------------------------------------------------------------------

@dataclass
class _Joint:
    """A property of several networks (or of related inputs) as one: the original property and
    its text, the ONNX file of each declared network, the InputMap of the case, the networks in
    float64 (OnnxNetwork) for the check, and the counterexample the confirm check took."""

    prop: object
    text: str
    paths: dict
    imap: object
    nets: list
    found: tuple = None


def _load_joint(field, text, backend, device):
    """The instance of a property of several networks: the joint network (cora.nn.joint_network) on
    the interval of its new inputs, the unsafe polytopes those of the stacked outputs. One case (one
    input set) is supported; a network that does not lower is unknown, with the reason."""
    import cora

    from .counterexample import model_paths

    prop = parse_vnnlib(text, None, None)
    if prop.version != 2:
        raise NotImplementedError("nn_verify: several networks need a VNN-LIB 2.0 property")
    if len(prop.cases) != 1:
        raise NotImplementedError("nn_verify: a joint network of one input set is supported")
    paths = model_paths(prop.query, field)
    if any(len(info.inputs) != 1 or len(info.outputs) != 1 for info in prop.networks):
        raise NotImplementedError("nn_verify: a network of one input and one output is supported")
    # each network once per file (equal-to: the same file), lowered without the Softmax drop
    loaded, nets, slices = {}, [], []
    for info in prop.networks:
        path = paths[info.name]
        if path not in loaded:
            net = OnnxNetwork.load(path)
            lowered, why = net.layers()
            loaded[path] = (net, lowered, why)
        net, lowered, why = loaded[path]
        if not lowered:
            return Instance(str(field), None, why, None, "")
        if (net.num_inputs, net.num_outputs) != (info.num_inputs, info.num_outputs):
            raise ValueError(f"nn_verify: the network {info.name} does not match its declaration")
        nets.append(lowered)
        offset = info.inputs[0][2]
        slices.append(slice(offset, offset + info.num_inputs))
    case = prop.cases[0]
    imap = InputMap(case.lo, case.hi, case.relations)
    try:
        steps = joint_layers(imap, nets, slices)
    except NotImplementedError as error:
        return Instance(str(field), None, str(error), None, "")
    if backend == "auto":
        backend = choose_backend(steps, device)
    convert = (lambda a: torch.from_numpy(a).to(device)) if backend == "torch" else (lambda a: a)
    try:
        network = cora.nn.NeuralNetwork(cora_layers(steps, convert))
    except (ValueError, TypeError, RuntimeError, NotImplementedError) as error:
        return Instance(str(field), None, f"the C++ network refuses a layer: {error}", None, "")
    # the verifier's property: the interval of the new inputs, the polytopes of the stacked
    # outputs
    search = Property(2, imap.dim, prop.num_outputs,
                      [Case(imap.lo, imap.hi, case.polytopes)], prop.source, prop.networks)
    float64 = [loaded[paths[info.name]][0].cast(dtype=torch.float64) for info in prop.networks]
    joint = _Joint(prop, text, paths, imap, float64)
    return Instance(str(field), network, "", search, text, backend, joint=joint)


class _JointConfirm:
    """The check of a candidate w of the joint network: the stacked inputs of w (InputMap) in
    float32, the written counterexample CORRECT by VNN-COMP's checker (onnxruntime on each
    network), and every assertion of the property true for the networks in float64 as well. The
    stacked outputs, or None; the counterexample taken in the instance's joint.found."""

    def __init__(self, instance):
        self.joint = instance.joint

    def __call__(self, w):
        joint = self.joint
        prop = joint.prop
        v = joint.imap.inputs(np.asarray(w, dtype=float))[0].astype(np.float32)
        # each network's outputs by onnxruntime, as the scoring replays them
        ys = []
        for info in prop.networks:
            x = v[info.inputs[0][2] : info.inputs[0][2] + info.num_inputs]
            sess = counterexample._session_v2(joint.paths[info.name])
            onnx_in = sess.get_inputs()[0]
            shape = [d if isinstance(d, int) and d > 0 else 1 for d in onnx_in.shape]
            ys.append(sess.run(None, {onnx_in.name: x.reshape(shape)})[0].reshape(-1))
        y = np.concatenate(ys)
        text = counterexample.write_counterexample(v, y, prop)
        result, _ = counterexample.check_counterexample(joint.paths, None, text, joint.text)
        if result != counterexample.CORRECT or not self._holds_float64(v):
            return None
        joint.found = (v, y.astype(np.float32), text)
        return y.astype(np.float64)

    def _holds_float64(self, v):
        """Whether every assertion on outputs holds on the float32 inputs v with the networks in
        float64 (those of the inputs alone the scoring's check decided, in float32)."""
        joint, assignment, inputs = self.joint, {}, set()
        for info, net in zip(joint.prop.networks, joint.nets, strict=True):
            (name, shape, offset), = info.inputs
            x = torch.from_numpy(v[offset : offset + info.num_inputs].astype(np.float64))
            with torch.no_grad():
                y = net(x.reshape(1, -1)).reshape(-1).numpy()
            assignment[name] = x.numpy().reshape(shape)
            inputs.add(name)
            (out_name, out_shape, _), = info.outputs
            assignment[out_name] = y.reshape(out_shape)
        return all(counterexample._eval_bool(a.expr, assignment, 0.0)
                   for a in joint.prop.query.assertions
                   if not counterexample._variables(a.expr) <= inputs)


# A nonlinear property ----------------------------------------------------------------------------

def _load_nonlinear(onnx_path, net, text, error):
    """The instance of a 2.0 property that is no union of output polytopes (products of
    variables, inputs compared with outputs, !=): its NonlinearProperty on the network in float64
    (Eigen, the output Softmax kept); a property it cannot take raises the parser's error."""
    import vnnlib

    import cora

    from .nonlinear_property import NonlinearProperty

    if not VERSION_2.search(text):
        raise error
    try:
        prop = NonlinearProperty(vnnlib.parse_query_string(positional(text)))
    except NotImplementedError:
        raise error from None
    if (prop.num_inputs, prop.num_outputs) != (net.num_inputs, net.num_outputs):
        raise ValueError("vnnlib: the property's input or output does not match the network")
    lowered, why = net.layers()
    if not lowered or any(isinstance(step, dict) for step in lowered):
        return Instance(str(onnx_path), None, why or "nonlinear property: dense layers only",
                        None, "")
    steps = [step if isinstance(step, str) else (step[0].numpy(), step[1].numpy())
             for step in lowered]
    network = cora.nn.NeuralNetwork(cora_layers(steps))
    return Instance(str(onnx_path), network, "", None, text, "eigen", nonlinear=(prop, steps))


def _verify_nonlinear(instance, timeout):
    """The branch and bound of a nonlinear property; a counterexample is the scoring's CORRECT
    (onnxruntime's float32 outputs: adaptive_cruise_control's are counterexamples by the float32
    rounding of its clamp, which the real network only touches)."""
    from .nonlinear_property import branch_and_bound

    (prop, steps), onnx_path = instance.nonlinear, instance.onnx_path
    session = counterexample._session_v2(onnx_path)
    onnx_in = session.get_inputs()[0]
    shape = [d if isinstance(d, int) and d > 0 else 1 for d in onnx_in.shape]
    writer = Property(2, prop.num_inputs, prop.num_outputs, [], prop.query)
    found = {}

    def replay(x):
        # the outputs of float32 points by onnxruntime, one point per run (the declared shape)
        return np.stack([session.run(None, {onnx_in.name: p.reshape(shape)})[0].reshape(-1)
                         for p in x]) if len(x) else np.zeros((0, prop.num_outputs), np.float32)

    def check(x):
        y = replay(x[None])[0]
        text = counterexample.write_counterexample(x, y, writer)
        result, _ = counterexample.check_counterexample(onnx_path, None, text, instance.vnnlib_text)
        if result != counterexample.CORRECT:
            return False
        found.update(x=x, y=y.astype(np.float32), text=text)
        return True

    start = time.monotonic()
    status, _, stats = branch_and_bound(prop, instance.network, steps, timeout, replay, check)
    stats = {f"nonlinear_{k}": v for k, v in stats.items()}
    stats.update(bounding="nonlinear-bab", seconds=time.monotonic() - start)
    if status != "sat":
        return VerifyResult(status, stats=stats)
    return VerifyResult("sat", found["x"], found["y"], found["text"], stats)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
