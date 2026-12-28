"""vnnlib - a VNN-LIB 1.0 or 2.0 property as input intervals and disjunctions of output polytopes

A property is a list of cases; a case is an input interval [lo, hi] and the unsafe output set, a
union of polytopes {y : A y <= b}. The property is violated (sat) if some input of an interval maps
into the union of its case. A 2.0 property may declare several networks (VNN-COMP 2026's equal-to
and isomorphic-to pairs): their inputs and their outputs are stacked in the order of declaration
(Property.networks gives the offsets), and the input constraints that relate inputs (X_f[i] ==
X_g[i], X_g[0] <= X_f[0]) are the case's relations, sum_i a_i x_i + c <= 0 (cora.nn.joint_network
turns them into an interval of new inputs). The file is read by cora::nn::parse_vnnlib (C++),
1.0 and 2.0 alike; the query of the reference parser (the vnnlib package) is built only where the
scoring of a counterexample or a nonlinear property needs it. Inputs and outputs are indexed flat,
in C order of their ONNX shapes.

Syntax:
          prop = read_vnnlib(path, num_inputs, num_outputs)
          prop = parse_vnnlib(text, num_inputs, num_outputs)
          specs = prop.specifications(case)
          text = to_vnnlib2(v1_text, input_shape, output_shape)

Inputs:
          path - the VNN-LIB file, .vnnlib or .vnnlib.gz
          text - the text of a VNN-LIB file
          num_inputs - the number of inputs of the network (for 2.0, None takes the stacked inputs
            of the declared networks)
          num_outputs - the number of outputs of the network (for 2.0, None likewise)
          case - the index of the case (default 0)
          v1_text - the text of a VNN-LIB 1.0 file
          input_shape - the ONNX shape of the input, e.g. (1, 5)
          output_shape - the ONNX shape of the output, e.g. (1, 5)

Outputs:
          prop - the property: prop.cases[k].lo and .hi are the float64 input interval (n),
            .polytopes the unsafe polytopes [(A, b)] with A (k, m) and b (k), .relations the
            relations [({input: a_i}, c)] of sum a_i x_i + c <= 0; prop.networks is the list of
            NetworkInfo of a 2.0 query (None for 1.0)
          specs - one Specification.unsafe_set per polytope of the case
          text - the 2.0 form of the 1.0 file, as VNN-COMP's repository writes it

See also: cora.nn.onnx_network, cora.nn.counterexample, docs/nn_verification.md
"""

# Authors:       Claude Opus 5.5
# Written:       21-November-2026
# Last update:   29-November-2026 (several networks, relations of inputs, boxes parsed once)
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import functools
import gzip
import math
import re
from dataclasses import dataclass, field
from decimal import Decimal

import numpy as np


@dataclass
class Case:
    """An input interval [lo, hi] and the unsafe outputs: the union of the polytopes A y <= b."""

    lo: np.ndarray
    hi: np.ndarray
    polytopes: list = field(default_factory=list)
    relations: list = field(default_factory=list)  # [({input: a}, c)]: sum a x + c <= 0


@dataclass
class NetworkInfo:
    """A network of a 2.0 query: its name, its inputs and outputs as (name, shape, offset) in the
    stacked inputs and outputs, and the network it is equal-to or isomorphic-to (or "")."""

    name: str
    inputs: list
    outputs: list
    equal_to: str = ""
    isomorphic_to: str = ""

    @property
    def num_inputs(self):
        return sum(math.prod(shape) for _, shape, _ in self.inputs)

    @property
    def num_outputs(self):
        return sum(math.prod(shape) for _, shape, _ in self.outputs)


@dataclass
class Property:
    """A VNN-LIB property: its version (1 or 2), its cases, and the 2.0 query (None for 1.0)."""

    version: int
    num_inputs: int
    num_outputs: int
    cases: list
    source: object = None  # the text of a 2.0 property, or its query
    networks: list = None  # [NetworkInfo] of a 2.0 query

    @property
    def query(self):
        """The query of the reference parser (2.0), without the interval lines; None for 1.0."""
        if isinstance(self.source, str):
            self.source = parse_with_boxes(self.source)[0]
        return self.source

    def specifications(self, case=0):
        """The unsafe sets of a case as Specification objects (one per polytope)."""
        import cora

        return [
            cora.specification.Specification.unsafe_set(cora.sets.Polytope(A, b))
            for A, b in self.cases[case].polytopes
        ]

    def stacked(self):
        """All polytopes of all cases as arrays padded to one row count: case index (P,), A
        (P, K, m), b (P, K); a padding row is 0 <= +inf, which never decides."""
        rows = max(A.shape[0] for c in self.cases for A, _ in c.polytopes)
        index, As, bs = [], [], []
        for k, case in enumerate(self.cases):
            for A, b in case.polytopes:
                index.append(k)
                As.append(np.vstack([A, np.zeros((rows - A.shape[0], self.num_outputs))]))
                bs.append(np.concatenate([b, np.full(rows - b.shape[0], np.inf)]))
        return np.array(index), np.array(As), np.array(bs)


def read_vnnlib(path, num_inputs, num_outputs):
    """The property of a VNN-LIB file (.vnnlib or .vnnlib.gz); the version from its header."""
    return parse_vnnlib(read_text(path), num_inputs, num_outputs)


def parse_vnnlib(text, num_inputs, num_outputs):
    """The property of a VNN-LIB text; num_inputs and num_outputs None take the stacked inputs and
    outputs that the file declares."""
    from .._cora import parse_vnnlib as parse

    parsed = parse(text, num_inputs, num_outputs)
    cases = [
        Case(c.lo, c.hi, [(P.A, P.b) for P in c.polytopes], [(dict(r.a), r.c) for r in c.relations])
        for c in parsed.cases
    ]
    if parsed.version == 1:
        return Property(1, parsed.num_inputs, parsed.num_outputs, cases)
    networks = [
        NetworkInfo(net.name, *([(v.name, tuple(v.shape), v.offset) for v in side]
                                for side in (net.inputs, net.outputs)),
                    net.equal_to, net.isomorphic_to)
        for net in parsed.networks
    ]
    return Property(2, parsed.num_inputs, parsed.num_outputs, cases, text, networks)


def to_vnnlib2(text, input_shape, output_shape, input_type="float32", output_type="float32"):
    """The VNN-LIB 2.0 form of a 1.0 text, as VNN-COMP's benchmark repository writes it: a
    declare-network of the ONNX shapes, X_i and Y_j as indices into them, the rest kept."""

    def index(match):
        name, flat = match.group(1), int(match.group(2))
        shape = input_shape if name == "X" else output_shape
        return f"{name}[{','.join(str(int(i)) for i in np.unravel_index(flat, shape))}]"

    dims = lambda s: "[" + ", ".join(str(d) for d in s) + "]"  # noqa: E731
    head = [
        "(vnnlib-version <2.0>)",
        "",
        "(declare-network N",
        f"    (declare-input  X {input_type} {dims(input_shape)})",
        f"    (declare-output Y {output_type} {dims(output_shape)})",
        ")",
    ]
    # the declarations of 1.0 go; every X_i and Y_j becomes an index
    body = [line for line in text.splitlines() if not DECLARE.match(line.strip())]
    body = [re.sub(r"\b([XY])_(\d+)\b", index, line) for line in body]
    # an integer constant is a real one in 2.0 (its type checker refuses 1 for a float32)
    body = [
        line
        if line.lstrip().startswith(";")
        else re.sub(r"(?<=[\s(])(-?\d+)(?=[\s)])", r"\1.0", line)
        for line in body
    ]
    # an exponent is no 2.0 number: the same digits positionally (1e-06: 0.000001)
    return positional("\n".join(head + body) + "\n")


def positional(text):
    """The text with every number in exponent form (2.1e-05) written positionally (0.000021), the
    same digits (Decimal, no rounding), as VNN-COMP's 2.0 files write it; comment lines kept."""

    def plain(match):
        out = format(Decimal(match.group(0)), "f")
        return out if "." in out else out + ".0"

    lines = text.split("\n")
    return "\n".join(
        line if line.lstrip().startswith(";") else EXPONENT.sub(plain, line) for line in lines
    )


@functools.lru_cache(maxsize=2)
def parse_with_boxes(text):
    """(query, intervals) of a 2.0 text: the reference parser's query of the text without its
    interval lines, (assert (and (>= X[i] a) (<= X[i] b))) of one declared input each (or <= first),
    and those as intervals {input name: (flat indices, lower, upper bounds)}; the whole text by the
    parser (intervals {}) if an interval line names no input, or not by its full index. An interval
    line is a conjunct of every case, as the parser makes it. Parsed once per text (the load and the
    scoring's check of a counterexample read the same text: smart_turn's 120 MB, 10 s), the bounds
    read-only."""
    import vnnlib

    lines, rest, found = text.split("\n"), [], []
    for line in lines:
        match = BOX_LINE.fullmatch(line) if line.startswith("(assert (and (") else None
        if match and match.group(1) != match.group(5) and match.group(2, 3) == match.group(6, 7):
            found.append(match.groups())
        else:
            rest.append(line)
    if not found:
        return vnnlib.parse_query_string(positional(text)), {}
    query = vnnlib.parse_query_string(positional("\n".join(rest)))
    shapes = {d.name: tuple(int(s) for s in d.shape) for net in query.networks for d in net.inputs}
    per_name = {}
    for op, name, index, a, _, _, _, b in found:
        if op == "<=":
            a, b = b, a
        per_name.setdefault(name, []).append((index, a, b))
    boxes = {}
    for name, rows in per_name.items():
        shape = shapes.get(name)
        indices = [tuple(int(i) for i in index.split(",")) for index, _, _ in rows]
        if shape is None or any(len(i) != len(shape) for i in indices):
            return vnnlib.parse_query_string(positional(text)), {}
        indices = np.array(indices, dtype=np.int64).reshape(len(rows), len(shape))
        if np.any(indices >= np.array(shape, dtype=np.int64)):
            return vnnlib.parse_query_string(positional(text)), {}
        flat = np.ravel_multi_index(tuple(indices.T), shape) if shape else np.zeros(len(rows), int)
        boxes[name] = (np.asarray(flat, dtype=np.int64),
                       np.array([float(a) for _, a, _ in rows]),
                       np.array([float(b) for _, _, b in rows]))
        for array in boxes[name]:
            array.setflags(write=False)
    return query, boxes


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

# An interval line of one input: (assert (and (>= X[0,1] 0.25) (<= X[0,1] 0.5))), either bound first
NUMBER = r"(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
BOX_LINE = re.compile(r"\s*\(assert \(and \((<=|>=) ([A-Za-z_][\w.]*)\[(\d+(?:, ?\d+)*)\] "
                      + NUMBER + r"\) \((<=|>=) ([A-Za-z_][\w.]*)\[(\d+(?:, ?\d+)*)\] "
                      + NUMBER + r"\)\)\)\s*")

DECLARE = re.compile(r"^\(declare-const (X|Y)_(\S+) Real\)$")

EXPONENT = re.compile(r"(?<![\w.\[,])-?\d+(\.\d*)?[eE][-+]?\d+(?![\w.])")

VERSION_2 = re.compile(r"\(\s*vnnlib-version\s*<\s*2\.0\s*>\s*\)")


def read_text(path):
    """The text of a file, gzipped or not."""
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return stream.read()
    with open(path, encoding="utf-8") as stream:
        return stream.read()


# ----------------------------------------  END OF CODE  ----------------------------------------- #
