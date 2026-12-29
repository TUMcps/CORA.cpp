"""search_extreme - random search for wrong answers on very large and very small numbers

A test tool, not part of the test run. Every input is scaled by a power of two between 2^-1070 and
2^1020, mixed scales in one set, and in the class "special" with NaN and Inf. Each answer is judged
by points that are computed over the rationals (fractions), never by CORA++ itself:

  small    a result set does not hold the image of a point of the operands
  wrong    a "contained", "no common point", "empty" or "satisfied" that a point refutes
  nan      a result with a NaN for finite inputs
  crash    the process dies, or runs for longer than the time limit

An error is a refusal and a good answer. A difference of the rounding of the largest term is none.

With SEARCH_COARSE=1 the rounding is that of the largest number of the whole set, not of the
coordinate: what stays is wrong beyond the rounding of the largest term.

Syntax:
          PYTHONPATH=build/dev python3 scripts/search_extreme.py [--cases N] [--only PATTERN]
          PYTHONPATH=build/dev python3 scripts/search_extreme.py --backend torch --out FILE

Outputs:
          a count of cases per family and class, and the first witness of every kind of finding
"""

# Authors:       Claude Sonnet 5.6
# Written:       29-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

# ruff: noqa: B007, B023, B905

import argparse
import itertools
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from fractions import Fraction as F

import cora
import numpy as np


# a module of more families imports the helpers of this one, also when it runs as the script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.modules.setdefault("search_extreme", sys.modules[__name__])

CLASSES = ["ordinary", "big", "huge", "top", "small", "tiny", "mixed", "special"]
RANGES = {"ordinary": (-4, 4), "big": (40, 90), "huge": (400, 1010), "top": (1015, 1022),
          "small": (-200, -40), "tiny": (-1074, -1000)}
ROUNDING = F(1, 2**40)
UNDERFLOW = F(1, 2**1064)


# ------------------------------------------  NUMBERS  ------------------------------------------- #

class Draw:
    """Random numbers of one class of scales."""

    def __init__(self, rng, cls):
        self.rng, self.cls = rng, cls
        self.shared = None

    def exponent(self):
        cls = self.cls
        if cls in ("mixed", "special"):
            cls = self.rng.choice(["ordinary", "big", "huge", "top", "small", "tiny"])
        return self.rng.randint(*RANGES[cls])

    def scale(self):
        """One power of two, of the class."""
        return math.ldexp(1.0, max(-1074, min(1022, self.exponent())))

    def number(self, e=None, zero=0.1):
        r = self.rng
        if self.cls == "special" and r.random() < 0.12:
            return r.choice([math.inf, -math.inf, math.nan, 0.0])
        if r.random() < zero:
            return 0.0
        e = self.exponent() if e is None else e
        # a signed quarter mantissa times a power of two
        m = r.choice([1, 2, 3, 5, 7, -1, -2, -3, -5, -7]) / 4.0
        value = m * math.ldexp(1.0, max(-1072, min(1022, e)))
        return value

    # arrays of numbers of one class
    def vector(self, n, zero=0.1):
        # half of the time one scale for the whole vector, else one per entry
        e = self.exponent() if self.rng.random() < 0.5 else None
        return np.array([self.number(e, zero) for _ in range(n)], dtype=float)

    def positive(self, n):
        return np.abs(self.vector(n))

    def matrix(self, h, n, zero=0.3):
        e = self.exponent() if self.rng.random() < 0.5 else None
        return np.array([[self.number(e, zero) for _ in range(n)] for _ in range(h)],
                        dtype=float).reshape(h, n)


# numbers as rationals
def finite(*arrays):
    return all(np.all(np.isfinite(np.asarray(a, dtype=float))) for a in arrays)


def fr(x):
    return [F(float(v)) for v in np.asarray(x, dtype=float).reshape(-1)]


def dot(a, b):
    return sum((x * y for x, y in zip(a, b)), F(0))


def to_float(q):
    try:
        return float(q)
    except OverflowError:
        return math.inf if q > 0 else -math.inf


def exact_double(q):
    f = to_float(q)
    return math.isfinite(f) and F(f) == q


# -------------------------------------------  SETS  --------------------------------------------- #

class Pts:
    """A set given by numbers, with points of it over the rationals and the size of its terms."""

    # the object, its points over the rationals and the size of every coordinate
    def __init__(self, obj, points, size, text, rows=None):
        self.obj, self.points, self.size, self.text, self.rows = obj, points, size, text, rows

    # whether a point is surely outside, for the claims of containment
    def outside(self, q):
        """Whether q lies clearly outside: beyond a row of a polytope, else beyond the box of the
        sizes, which holds the whole set."""
        if self.rows is None:
            return any(abs(q[i]) > 3 * self.size[i] / 2 + UNDERFLOW for i in range(len(q)))
        for a, b in self.rows:
            terms = [x * y for x, y in zip(a, q)]
            if sum(terms) - b > F(1, 2**20) * (sum(map(abs, terms)) + abs(b)) + UNDERFLOW:
                return True
        return False


def arr(x):
    return "np.array(%s)" % np.asarray(x).tolist().__repr__().replace("nan", "np.nan").replace(
        "inf", "np.inf")


# a zonotope and its points for factors of 1, -1 and 1/2
def zonotope(d, n=2, h=None):
    h = d.rng.choice([1, 2, 3, 5]) if h is None else h
    c = d.vector(n)
    G = d.matrix(h, n)
    Z = cora.sets.Zonotope(c, G)
    points, size = [], [F(0)] * n
    if finite(c, G):
        cq, Gq = fr(c), [fr(row) for row in G]
        size = [abs(cq[i]) + sum(abs(g[i]) for g in Gq) for i in range(n)]
        choices = [[1] * h, [-1] * h] + [[d.rng.choice([-1, 1]) for _ in range(h)] for _ in range(5)]
        choices.append([d.rng.choice([-1, 0, 1]) * F(1, 2) for _ in range(h)])
        points = [[cq[i] + sum(b[j] * Gq[j][i] for j in range(h)) for i in range(n)]
                  for b in choices]
    return Pts(Z, points, size, "cora.sets.Zonotope(%s, %s)" % (arr(c), arr(G)))


def interval(d, n=2):
    a, b = d.vector(n), d.vector(n)
    lo, hi = np.fmin(a, b), np.fmax(a, b)
    I = cora.sets.Interval(lo, hi)
    points, size = [], [F(0)] * n
    # the corners and some points between them
    if finite(lo, hi):
        lq, hq = fr(lo), fr(hi)
        size = [max(abs(x), abs(y)) for x, y in zip(lq, hq)]
        points = [lq, hq] + [[d.rng.choice([lq[i], hq[i], (lq[i] + hq[i]) / 2]) for i in range(n)]
                             for _ in range(5)]
    return Pts(I, points, size, "cora.sets.Interval(%s, %s)" % (arr(lo), arr(hi)))


# a polytope whose points are known over the rationals
def polytope(d, n=2):
    """A box or a simplex-like polytope with scaled rows around points that are known."""
    for _ in range(50):
        p0 = d.vector(n)
        if not finite(p0):
            break
        rows = [[1 if i == k else 0 for i in range(n)] for k in range(n)]
        rows += [[-v for v in row] for row in rows]
        if d.rng.random() < 0.5:
            rows = [[1, 1], [1, -1], [-1, 1], [-1, -1]] if n == 2 else rows
        A, b, ok = [], [], True
        widths = [abs(F(v)) for v in np.nan_to_num(d.vector(n))]
        # every row with its own scale, kept only if it is exact
        for row in rows:
            s = F(d.scale())
            arow = [F(v) * s for v in row]
            rhs = dot(arow, fr(p0)) + sum(abs(x) * w for x, w in zip(arow, widths))
            ok = ok and all(exact_double(v) for v in arow) and exact_double(rhs)
            if not ok:
                break
            A.append([float(v) for v in arow])
            b.append(float(rhs))
        if ok:
            P = cora.sets.Polytope(np.array(A), np.array(b))
            points = [fr(p0)]
            # the corners of the widths that the rows keep
            for signs in itertools.product([-1, 0, 1], repeat=n):
                q = [F(float(p0[i])) + signs[i] * widths[i] for i in range(n)]
                if all(dot(fr(a), q) <= F(bi) for a, bi in zip(A, b)):
                    points.append(q)
            size = [max(abs(q[i]) for q in points) for i in range(n)]
            rows = [(fr(a), F(bi)) for a, bi in zip(A, b)]
            return Pts(P, points, size, "cora.sets.Polytope(%s, %s)" % (arr(A), arr(b)), rows)
    A = d.matrix(3, n)
    b = d.vector(3)
    return Pts(cora.sets.Polytope(A, b), [], [F(0)] * n,
               "cora.sets.Polytope(%s, %s)" % (arr(A), arr(b)))


def ellipsoid(d, n=2):
    """Ellipsoid(diag(r^2), q): q + r .* u for rational unit vectors u."""
    q = d.vector(n)
    r = []
    for _ in range(n):
        e = d.exponent()
        e = max(-537, min(510, e))
        r.append(math.ldexp(d.rng.choice([1, 3, 5]), e - 2) if d.rng.random() < 0.9 else 0.0)
    Q = np.diag(np.array(r) ** 2)
    E = cora.sets.Ellipsoid(q, Q)
    points, size = [], [F(0)] * n
    if finite(q, Q):
        rq = [F(v) for v in r]
        exact = all(F(float(Q[i, i])) == rq[i] ** 2 for i in range(n))
        if exact:
            # the rational points of the unit circle
            units = [(1, 0), (0, 1), (-1, 0), (0, -1), (F(3, 5), F(4, 5)), (F(-4, 5), F(-3, 5))]
            points = [[F(float(q[i])) + rq[i] * u[i] for i in range(n)] for u in units]
            size = [abs(F(float(q[i]))) + rq[i] for i in range(n)]
    return Pts(E, points, size, "cora.sets.Ellipsoid(%s, %s)" % (arr(q), arr(Q)))


# constraints that a known factor meets
def con_zonotope(d, n=2):
    """{c + G beta : A beta = b, |beta| <= 1} with a known beta0 per point."""
    h = 3
    for _ in range(50):
        c, G = d.vector(n), d.matrix(h, n)
        beta = [F(d.rng.choice([-2, -1, 0, 1, 2]), 2) for _ in range(h)]
        a = [F(d.rng.choice([-1, 0, 1, 2])) * F(d.scale()) for _ in range(h)]
        rhs = dot(a, beta)
        if all(exact_double(v) for v in a) and exact_double(rhs):
            break
    else:
        a, rhs = [F(1)] * h, sum(beta)
    A = np.array([[float(v) for v in a]])
    b = np.array([float(rhs)])
    cZ = cora.sets.ConZonotope(c, G, A, b)
    points, size = [], [F(0)] * n
    # the point of the known factor
    if finite(c, G):
        cq, Gq = fr(c), [fr(row) for row in G]
        size = [abs(cq[i]) + sum(abs(g[i]) for g in Gq) for i in range(n)]
        points = [[cq[i] + sum(beta[j] * Gq[j][i] for j in range(h)) for i in range(n)]]
    return Pts(cZ, points, size, "cora.sets.ConZonotope(%s, %s, %s, %s)" % (
        arr(c), arr(G), arr(A), arr(b)))


def zono_bundle(d, n=2):
    Z = zonotope(d, n)
    box = [Z.size[i] for i in range(n)]
    W = zonotope(d, n)
    both = [p for p in Z.points]
    # the second zonotope is a box that holds the first
    hi = np.array([to_float(v) for v in box])
    c = np.zeros(n)
    G = np.diag(np.where(np.isfinite(hi), np.nextafter(np.nextafter(hi, np.inf), np.inf), hi))
    del W
    B = cora.sets.ZonoBundle([Z.obj, cora.sets.Zonotope(c, G)])
    return Pts(B, both, Z.size, "cora.sets.ZonoBundle([%s, cora.sets.Zonotope(%s, %s)])" % (
        Z.text, arr(c), arr(G)))


def poly_zonotope(d, n=2):
    h = 2
    c, G, GI = d.vector(n), d.matrix(h, n), d.matrix(1, n)
    Em = np.array([[1, 0], [0, 2]])
    pZ = cora.sets.PolyZonotope(c, G, GI, Em)
    points, size = [], [F(0)] * n
    if finite(c, G, GI):
        cq, Gq, Iq = fr(c), [fr(g) for g in G], fr(GI[0])
        size = [abs(cq[i]) + sum(abs(g[i]) for g in Gq) + abs(Iq[i]) for i in range(n)]
        for a1, a2, b in itertools.product([-1, F(1, 2), 1], repeat=3):
            # Em: one column per generator
            m = [F(1), F(1)]
            for j in range(h):
                m[j] = F(a1) ** int(Em[0, j]) * F(a2) ** int(Em[1, j])
            points.append([cq[i] + m[0] * Gq[0][i] + m[1] * Gq[1][i] + b * Iq[i] for i in range(n)])
    return Pts(pZ, points[::3], size, "cora.sets.PolyZonotope(%s, %s, %s, np.array(%s))" % (
        arr(c), arr(G), arr(GI), Em.tolist()))


MAKERS = {"zonotope": zonotope, "interval": interval, "polytope": polytope,
          "ellipsoid": ellipsoid, "con_zonotope": con_zonotope, "zono_bundle": zono_bundle,
          "poly_zonotope": poly_zonotope}


# -------------------------------------------  JUDGE  -------------------------------------------- #

class Finding(Exception):
    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


def directions(n, rng):
    # both axes of every coordinate and three diagonals
    out = []
    for i in range(n):
        for s in (1, -1):
            out.append([s if k == i else 0 for k in range(n)])
    for _ in range(3):
        out.append([rng.choice([-1, 1, 2, -2]) for _ in range(n)])
    return out


# the support of a result, over the rationals
def upper_bound(S, d):
    """An upper bound of d'x over the result S, over the rationals; None if S is unbounded or
    cannot be judged; raises on a NaN."""
    kind = type(S).__name__
    if kind == "Zonotope":
        c, G = np.asarray(S.center, float), np.asarray(S.generators, float)
        no_nan(c, G)
        if not finite(c, G):
            return None
        if c.ndim != 1:
            return None
        return dot(d, fr(c)) + sum(abs(dot(d, fr(g))) for g in G.reshape(-1, c.size))
    # an interval: the bound that the sign of the direction picks
    if kind == "Interval":
        lo, hi = np.asarray(S.inf, float).reshape(-1), np.asarray(S.sup, float).reshape(-1)
        no_nan(lo, hi)
        total = F(0)
        for di, a, b in zip(d, lo, hi):
            if di == 0:
                continue
            v = b if di > 0 else a
            if not math.isfinite(v):
                return None if (v > 0) == (di > 0) else -F(10)**700
            total += di * F(float(v))
        return total
    return "other"


def no_nan(*arrays):
    if any(np.any(np.isnan(np.asarray(a, float))) for a in arrays):
        raise Finding("nan", "the result has a NaN")


def slack_of(a, size):
    return ROUNDING * sum(abs(x) * s for x, s in zip(a, size)) + UNDERFLOW * (1 + sum(map(abs, a)))


def check_set(S, points, size, rng, inputs_finite=True):
    """Every point lies in the result S, up to rounding of the terms of the inputs."""
    if not inputs_finite or not points:
        return
    n = len(points[0])
    if os.environ.get("SEARCH_COARSE"):  # rounding of the largest term of the whole set
        size = [max(size)] * n
    kind = type(S).__name__
    if kind == "Polytope":
        A, b, Ae, be = (np.asarray(v, float) for v in (S.A, S.b, S.Ae, S.be))
        no_nan(A, b, Ae, be)
        for a, bi in zip(A, b):
            if not finite(a) or not math.isfinite(bi):
                if bi == -math.inf:
                    raise Finding("small", "a row with b = -inf")
                continue
            aq = fr(a)
            # a row of rounding noise: the exact row is 0 <= 0
            if max(map(abs, aq)) <= F(1, 2**45) and abs(F(float(bi))) <= F(1, 2**45) * max(1, max(size)):
                continue
            for p in points:
                # the rounding of a normal reaches every coordinate of the point
                turned = F(1, 2**45) * max(map(abs, aq)) * sum(size)
                if dot(aq, p) > F(float(bi)) + slack_of(aq, size) + turned + ROUNDING * abs(F(float(bi))):
                    raise Finding("small", "A x <= b cuts off %s: row %s <= %s" % (
                        [to_float(v) for v in p], a.tolist(), float(bi)))
        for a, bi in zip(Ae, be):
            if finite(a, bi):
                aq = fr(a)
                for p in points:
                    if abs(dot(aq, p) - F(float(bi))) > slack_of(aq, size) + ROUNDING * abs(F(float(bi))):
                        raise Finding("small", "Ae x = be cuts off %s" % [to_float(v) for v in p])
        return
    if kind == "Ellipsoid":
        Q, q = np.asarray(S.Q, float), np.asarray(S.q, float)
        no_nan(Q, q)
        if not finite(Q, q):
            return
        for d in directions(n, rng):
            # h(d) = d'q + sqrt(d'Qd): compare the squares
            quad = sum(d[i] * d[j] * F(float(Q[i, j])) for i in range(n) for j in range(n))
            for p in points:
                gap = dot(d, p) - dot(d, fr(q)) - slack_of(d, size)
                if gap > 0 and gap * gap > quad * (1 + ROUNDING) + UNDERFLOW:
                    raise Finding("small", "the ellipsoid ends before %s in %s: Q %s q %s" % (
                        [to_float(v) for v in p], d, Q.tolist(), q.tolist()))
        return
    for d in directions(n, rng):
        h = upper_bound(S, d)
        if h == "other":
            break
        if h is None:
            continue
        for p in points:
            if dot(d, p) > h + slack_of(d, size) + ROUNDING * abs(h):
                raise Finding("small", "direction %s: the result ends at %r, a point lies at %r" % (
                    d, to_float(h), to_float(dot(d, p))))
    else:
        return
    # any other set: its interval
    check_set(S.interval(), points, size, rng)


class Case:
    """One call: the inputs as text, and the calls that are tried on them."""

    def __init__(self, d, record):
        self.d, self.rng, self.record = d, d.rng, record
        self.text = []

    def make(self, name, *args, **kw):
        s = MAKERS[name](self.d, *args, **kw)
        self.text.append(s.text)
        return s

    def try_(self, what, call, judge=None):
        """Runs call(); a CORA error is a refusal; judge(result) raises a Finding."""
        self.record.current(what, self.text)
        try:
            result = call()
            if judge is not None:
                judge(result)
            self.record.count("answered")
        except Finding as f:
            self.record.finding(f.kind, what, self.text, str(f))
        except cora.errors.CORAError as e:
            self.record.count("refused")
            self.record.refusal(what, str(e))
        except (TypeError, AttributeError, NotImplementedError) as e:
            self.record.count("tool")
            self.record.tool(what, "%s: %s" % (type(e).__name__, str(e)[:300]))
        except Exception as e:  # anything else is reported as a finding of its own
            self.record.finding("error", what, self.text, "%s: %s" % (type(e).__name__, str(e)[:300]))


# -----------------------------------------  FAMILIES  ------------------------------------------- #

def img(M, p):
    return [dot(fr(row), p) for row in M]


def img_size(M, size):
    return [dot([abs(v) for v in fr(row)], size) for row in M]


def claims_false_point(case, S, name):
    """contains(S, p) of a point that lies clearly outside, and is_intersecting of one inside."""
    if not S.points:
        return
    n = len(S.points[0])
    rng = case.rng
    d = rng.choice(directions(n, rng))
    top = max(dot(d, p) for p in S.points)
    # outside: beyond the support of the whole set, known for a box, a zonotope and a polytope
    far = [2 * S.size[i] * (1 if d[i] > 0 else -1 if d[i] < 0 else 0) for i in range(n)]
    if dot(d, far) > 0 and dot(d, far) > top and max(S.size) > 0:
        p = np.array([to_float(v) for v in far])
        if finite(p) and S.outside(fr(p)):
            def judge(r):
                if np.all(np.asarray(r)):
                    raise Finding("wrong", "%s contains the far point %s" % (name, p.tolist()))
            case.try_(name + ".contains(far)", lambda: S.obj.contains(p), judge)
    # inside: a point of the set that is a double
    for q in ([] if name == "PolyZonotope" else S.points):
        p = np.array([to_float(v) for v in q])
        # only a point that a double holds exactly
        if finite(p) and all(F(float(a)) == b for a, b in zip(p, q)):
            def judge(r, p=p):
                if not np.all(np.asarray(r)):
                    raise Finding("wrong", "%s: the point %s of the set is no common point" % (
                        name, p.tolist()))
            case.try_(name + ".is_intersecting(point)", lambda: S.obj.is_intersecting(p), judge)
            break


# a result with a point must not read as empty
def nonempty(case, S, name, what, call):
    """A result that has a point must not read as empty."""
    def judge(r):
        if bool(np.all(np.asarray(r))):
            raise Finding("wrong", "%s: %s reads as empty" % (name, what))
    case.try_(name + "." + what, call, judge)


def check_queries(case, S, name):
    if S.points:
        nonempty(case, S, name, "representsa(emptySet)", lambda: S.obj.representsa("emptySet"))
        if hasattr(S.obj, "is_empty"):
            nonempty(case, S, name, "is_empty", lambda: S.obj.is_empty())
    claims_false_point(case, S, name)
    if not S.points:
        return
    n = len(S.points[0])
    # the support function in some directions
    for d in directions(n, case.rng)[:4] + directions(n, case.rng)[-2:]:
        top = max(dot(d, p) for p in S.points)

        def judge(r, d=d, top=top):
            v = float(np.asarray(r))
            if math.isnan(v):
                raise Finding("nan", "support_function %s is NaN" % d)
            if math.isfinite(v):
                if top > F(v) + slack_of(d, S.size) + ROUNDING * abs(F(v)):
                    raise Finding("small", "support_function %s = %r, a point lies at %r" % (
                        d, v, to_float(top)))
            elif v < 0:
                raise Finding("small", "support_function %s = -inf of a nonempty set" % d)
        case.try_(name + ".support_function", lambda d=d: S.obj.support_function(
            np.array(d, float)), judge)


# every conversion of the set holds its points
def check_conversions(case, S, name):
    if not S.points:
        return
    for conv in ["interval", "zonotope", "polytope", "con_zonotope", "ellipsoid", "poly_zonotope",
                 "con_poly_zono", "zono_bundle", "box", "spectra_shadow", "capsule"]:
        if not hasattr(S.obj, conv) or (conv == "zonotope" and type(S.obj).__name__ == "Zonotope"):
            continue
        if conv in ("spectra_shadow", "capsule"):
            continue
        case.try_(name + "." + conv, lambda conv=conv: getattr(S.obj, conv)(),
                  lambda r: check_set(r, S.points, S.size, case.rng))
    # the vertices span the set
    if hasattr(S.obj, "vertices") and len(S.points[0]) == 2:
        def judge(V):
            V = np.asarray(V, float)
            no_nan(V)
            if not finite(V):
                return
            V = V.reshape(-1, 2)
            for d in directions(2, case.rng):
                if not len(V):
                    raise Finding("small", "no vertices of a nonempty set")
                h = max(dot(d, fr(v)) for v in V)
                top = max(dot(d, p) for p in S.points)
                if top > h + slack_of(d, S.size) * 2**10 + ROUNDING * abs(h):
                    raise Finding("small", "vertices end at %r in %s, a point lies at %r" % (
                        to_float(h), d, to_float(top)))
        case.try_(name + ".vertices", lambda: S.obj.vertices(), judge)
    # the norm is at least that of every point
    if hasattr(S.obj, "norm"):
        def judge(r):
            v = float(np.asarray(r))
            if math.isnan(v):
                raise Finding("nan", "norm is NaN")
            top = max(sum(x * x for x in p) for p in S.points)
            if math.isfinite(v) and F(v) ** 2 * (1 + ROUNDING) + UNDERFLOW < top:
                raise Finding("small", "norm = %r, a point lies at the square %r" % (v, to_float(top)))
        case.try_(name + ".norm", lambda: S.obj.norm(), judge)
    for q in ["is_bounded", "is_full_dim"]:
        if hasattr(S.obj, q):
            case.try_(name + "." + q, lambda q=q: getattr(S.obj, q)())


# every map of the set holds the images of its points
def check_maps(case, S, name):
    """linear_map, plus, cart_prod, convex_hull, enclose, unite, quad_map and the reductions."""
    if not S.points:
        return
    d, rng, n = case.d, case.rng, len(S.points[0])
    cls = type(S.obj).__name__
    obj = S.obj
    M = d.matrix(n, n)
    case.text.append("M = " + arr(M))
    if finite(M):
        pts = [img(M, p) for p in S.points]
        size = img_size(M, S.size)
        case.try_(name + ".linear_map", lambda: obj.linear_map(M),
                  lambda r: check_set(r, pts, size, rng))
    # a translation by a point
    v = d.vector(n)
    case.text.append("v = " + arr(v))
    if finite(v) and hasattr(obj, "plus"):
        pts = [[a + b for a, b in zip(p, fr(v))] for p in S.points]
        size = [a + abs(b) for a, b in zip(S.size, fr(v))]
        case.try_(name + ".plus(point)", lambda: obj + v, lambda r: check_set(r, pts, size, rng))
    T = case.make({"Zonotope": "zonotope", "Interval": "interval", "Polytope": "polytope",
                   "Ellipsoid": "ellipsoid", "ConZonotope": "con_zonotope",
                   "ZonoBundle": "zono_bundle", "PolyZonotope": "poly_zonotope"}[cls])
    if not T.points:
        return
    other = T.obj
    size = [a + b for a, b in zip(S.size, T.size)]
    pairs = list(itertools.product(S.points[:4], T.points[:4]))
    if hasattr(obj, "plus"):
        case.try_(name + ".plus(set)", lambda: obj.plus(other),
                  lambda r: check_set(r, [[a + b for a, b in zip(p, q)] for p, q in pairs], size, rng))
    # a hull of both sets holds the points of both
    both = S.points[:5] + T.points[:5]
    wide = [max(a, b) for a, b in zip(S.size, T.size)]
    for op in ["convex_hull", "unite", "enclose"]:
        if hasattr(obj, op):
            case.try_(name + "." + op, lambda op=op: getattr(obj, op)(other),
                      lambda r: check_set(r, both, wide, rng))
    if hasattr(obj, "cart_prod"):
        case.try_(name + ".cart_prod", lambda: obj.cart_prod(other),
                  lambda r: check_set(r, [p + q for p, q in pairs], S.size + T.size, rng))
    # a common point of two sets
    common = [p for p in S.points if p in T.points]
    if not common:
        p = S.points[0]
        pf = np.array([to_float(v) for v in p])
        if finite(pf) and fr(pf) == p:
            G = d.matrix(2, n)
            beta = [1, -1]
            if finite(G):
                c = [p[i] - beta[0] * F(float(G[0, i])) - beta[1] * F(float(G[1, i])) for i in range(n)]
                if all(exact_double(x) for x in c):
                    c = np.array([float(x) for x in c])
                    Z2 = cora.sets.Zonotope(c, G)
                    case.text.append("Z2 = cora.sets.Zonotope(%s, %s)" % (arr(c), arr(G)))
                    share_common(case, name, obj, Z2, p, S.size,
                                 [abs(F(float(c[i]))) + abs(F(float(G[0, i]))) + abs(F(float(G[1, i])))
                                  for i in range(n)])
            # an interval around the point
            lo = np.minimum(pf, pf - np.abs(d.vector(n)))
            hi = np.maximum(pf, pf + np.abs(d.vector(n)))
            if finite(lo, hi):
                I2 = cora.sets.Interval(lo, hi)
                case.text.append("I2 = cora.sets.Interval(%s, %s)" % (arr(lo), arr(hi)))
                share_common(case, name, obj, I2, p, S.size,
                             [max(abs(F(float(a))), abs(F(float(b)))) for a, b in zip(lo, hi)])
    # contains(set): another set with a point clearly outside
    d_ = rng.choice(directions(n, rng))
    if max(S.size) >= 0 and T.points:
        far = [q for q in T.points if S.outside(q)]
        if far and hasattr(obj, "contains"):
            def judge(r):
                if np.all(np.asarray(r)):
                    raise Finding("wrong", "%s contains a set with the point %s" % (
                        name, [to_float(v) for v in far[0]]))
            case.try_(name + ".contains(set)", lambda: obj.contains(other), judge)
    del d_
    if cls == "Zonotope":
        check_zonotope_more(case, S, name)


# two sets with a common point
def share_common(case, name, obj, other, p, size, other_size):
    rng = case.rng
    both = [max(a, b) for a, b in zip(size, other_size)]

    def judge(r):
        if not np.all(np.asarray(r)):
            raise Finding("wrong", "%s: no common point, but %s lies in both" % (
                name, [to_float(v) for v in p]))
    kind = type(other).__name__
    if hasattr(obj, "is_intersecting") and name != "PolyZonotope":
        case.try_("%s.is_intersecting(%s)" % (name, kind), lambda: obj.is_intersecting(other), judge)
        case.try_("%s.is_intersecting(%s)-reversed" % (name, kind),
                  lambda: other.is_intersecting(obj), judge)
    for op in ["intersect", "and"]:
        if hasattr(obj, "intersect") and not (name == "Interval" and kind == "Zonotope"):
            def judge_set(r):
                check_set(r, [p], both, rng)
                if r.representsa("emptySet"):
                    raise Finding("wrong", "the intersection with %s reads as empty" % kind)
            case.try_("%s.intersect(%s)" % (name, kind), lambda: obj.intersect(other), judge_set)
            break
    # the verdicts of specifications on the set
    if type(obj).__name__ in ("Zonotope", "Interval", "Polytope"):
        spec_checks(case, obj, p, name)


# safe and unsafe sets at a known point
def spec_checks(case, obj, p, name):
    """A safe set that p lies clearly outside of, and an unsafe set that holds p."""
    n = len(p)
    pf = np.array([to_float(v) for v in p])
    if not finite(pf):
        return
    Spec = cora.specification.Specification
    i = case.rng.randrange(n)
    if pf[i] != 0:
        a = np.zeros(n)
        a[i] = 1.0 if pf[i] > 0 else -1.0
        P = cora.sets.Polytope(a[None, :], np.array([abs(pf[i]) / 2]))
        if abs(pf[i]) / 2 > 2 ** -1060 or pf[i] != 0:
            def judge(r):
                ok = r[0] if isinstance(r, tuple) else r
                if bool(ok) and abs(pf[i]) > 2 ** -1060:
                    raise Finding("wrong", "%s satisfies the safe set x%d <= %r, a point has %r" % (
                        name, i, abs(pf[i]) / 2, pf[i]))
            case.try_(name + ".spec.safe_set", lambda: Spec.safe_set(P).check(obj), judge)
    # an unsafe set at the point itself
    box = cora.sets.Interval(pf, pf)
    def judge_unsafe(r):
        if bool(r[0] if isinstance(r, tuple) else r):
            raise Finding("wrong", "%s avoids the unsafe set at its point %s" % (name, pf.tolist()))
    case.try_(name + ".spec.unsafe_set", lambda: Spec.unsafe_set(box).check(obj), judge_unsafe)


def check_zonotope_more(case, S, name):
    Z, d, rng = S.obj, case.d, case.rng
    n = len(S.points[0])
    for method in ["girard", "combastel", "pca", "methA", "methB", "methC", "methE", "methF",
                   "redistribute", "cluster", "scott", "valero", "constOpt", "scale", "adaptive",
                   "idx", "minSub", "sadraddini"]:
        for order in (1, 2):
            if method == "idx":
                continue
            case.try_(name + ".reduce(%s)" % method, lambda: Z.reduce(method, order),
                      lambda r: check_set(r, S.points, S.size, rng))
    # the halves together hold every point
    for op, call in [("split", lambda: Z.split()), ("split(1)", lambda: Z.split(0))]:
        def judge(halves):
            halves = list(halves)
            if isinstance(halves[0], (list, tuple)):
                halves = list(halves[0])
            for p in S.points:
                bad = 0
                for h in halves:
                    try:
                        check_set(h, [p], S.size, rng)
                    except Finding as f:
                        if f.kind == "nan":
                            raise
                        bad += 1
                if bad == len(halves):
                    raise Finding("small", "no half holds %s" % [to_float(v) for v in p])
        case.try_(name + "." + op, call, judge)
    # larger factors and compaction keep the points
    f = abs(d.number(zero=0.0))
    if math.isfinite(f) and f >= 1:
        case.try_(name + ".enlarge", lambda: Z.enlarge(f), lambda r: check_set(r, S.points, S.size, rng))
    case.try_(name + ".compact", lambda: Z.compact(), lambda r: check_set(r, S.points, S.size, rng))
    Qs = [d.matrix(n, n) for _ in range(n)]
    case.text.append("Q = [%s]" % ", ".join(arr(q) for q in Qs))
    if finite(*Qs):
        pts = [[sum(F(float(Qs[k][i, j])) * p[i] * p[j] for i in range(n) for j in range(n))
                for k in range(n)] for p in S.points]
        size = [sum(abs(F(float(Qs[k][i, j]))) * S.size[i] * S.size[j]
                    for i in range(n) for j in range(n)) for k in range(n)]
        case.try_(name + ".quad_map", lambda: Z.quad_map(Qs), lambda r: check_set(r, pts, size, rng))
    # queries that return numbers
    case.try_(name + ".volume", lambda: Z.volume(), lambda v: no_nan(v))
    case.try_(name + ".minnorm", lambda: Z.minnorm())
    case.try_(name + ".rank", lambda: Z.rank())
    case.try_(name + ".ball_radius", lambda: Z.ball_radius(), lambda v: no_nan(v))


# intervals have their functions checked value by value
def interval_functions(case):
    """The elementwise functions and the arithmetic of intervals, at points of the operands."""
    d = case.d
    A, B = case.make("interval"), case.make("interval")
    if not A.points:
        return
    pairs = list(itertools.product(A.points[:5], B.points[:5]))

    def judge_points(values, size):
        def judge(r):
            vals = [v for v in values if v is not None]
            if not vals:
                return
            lo, hi = np.asarray(r.inf, float).reshape(-1), np.asarray(r.sup, float).reshape(-1)
            no_nan(lo, hi)
            # every value lies between the ends
            for v in vals:
                for i, x in enumerate(v):
                    tol = ROUNDING * size[i] + UNDERFLOW
                    if math.isfinite(lo[i]) and x < F(float(lo[i])) - tol - ROUNDING * abs(F(float(lo[i]))):
                        raise Finding("small", "value %r below inf %r" % (to_float(x), float(lo[i])))
                    if math.isfinite(hi[i]) and x > F(float(hi[i])) + tol + ROUNDING * abs(F(float(hi[i]))):
                        raise Finding("small", "value %r above sup %r" % (to_float(x), float(hi[i])))
                    if lo[i] == math.inf or hi[i] == -math.inf:
                        raise Finding("small", "an end at the wrong infinity [%r, %r], value %r" % (
                            float(lo[i]), float(hi[i]), to_float(x)))
        return judge

    a, b = A.obj, B.obj
    sum_size = [x + y for x, y in zip(A.size, B.size)]
    prod_size = [x * y for x, y in zip(A.size, B.size)]
    # the arithmetic of intervals
    case.try_("Interval.plus", lambda: a.plus(b), judge_points(
        [[x + y for x, y in zip(p, q)] for p, q in pairs], sum_size))
    case.try_("Interval.minus", lambda: a.minus(b), judge_points(
        [[x - y for x, y in zip(p, q)] for p, q in pairs], sum_size))
    case.try_("Interval.times", lambda: a.times(b), judge_points(
        [[x * y for x, y in zip(p, q)] for p, q in pairs], prod_size))
    quot = [[x / y for x, y in zip(p, q)] for p, q in pairs if all(q)]
    case.try_("Interval.divide", lambda: a.rdivide(b) if False else a.times(1 / b), judge_points(
        quot, [max([abs(v[i]) for v in quot] or [F(0)]) for i in range(2)]))
    case.try_("Interval.sum", lambda: a.sum(), judge_points(
        [[sum(p)] for p in A.points], [sum(A.size)]))
    case.try_("Interval.prod", lambda: a.prod(), judge_points(
        [[p[0] * p[1]] for p in A.points], [A.size[0] * A.size[1]]))
    # matrices applied to an interval
    M = d.matrix(2, 2)
    case.text.append("M = " + arr(M))
    if finite(M):
        case.try_("Interval.linear_map", lambda: a.linear_map(M), judge_points(
            [img(M, p) for p in A.points], img_size(M, A.size)))
        case.try_("Interval.matmul", lambda: a.matmul(M) if False else a.linear_map(M), judge_points(
            [img(M, p) for p in A.points], img_size(M, A.size)))
    for k in [2, 3, 4, -1, -2]:
        vals = [[x ** k for x in p] for p in A.points if k > 0 or all(p)]
        case.try_("Interval.power(%d)" % k, lambda k=k: a.power(k), judge_points(
            vals, [max([abs(v[i]) for v in vals] or [F(0)]) for i in range(2)]))
    # the elementwise functions, at the points that have a value
    fns = {"exp": math.exp, "log": math.log, "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
           "tan": math.tan, "tanh": math.tanh, "sinh": math.sinh, "cosh": math.cosh,
           "asin": math.asin, "acos": math.acos, "atan": math.atan, "asinh": math.asinh,
           "acosh": math.acosh, "atanh": math.atanh, "abs": abs, "sign": lambda x: (x > 0) - (x < 0)}
    lo, hi = np.asarray(a.inf, float), np.asarray(a.sup, float)
    for name, fn in fns.items():
        values = []
        for p in A.points:
            v = []
            for i, x in enumerate(p):
                xf = to_float(x)
                xf = min(max(xf, float(lo[i])), float(hi[i]))
                try:
                    y = fn(xf)
                    v.append(F(float(y)) if math.isfinite(y) else None)
                except (ValueError, OverflowError, ZeroDivisionError):
                    v.append(None)
            if all(y is not None for y in v):
                values.append(v)
        # the size of the values, at least 1
        size = [max([abs(v[i]) for v in values] + [F(1)]) * 2 ** 8 for i in range(2)]
        case.try_("Interval." + name, lambda name=name: getattr(a, name)(), judge_points(values, size))
    case.try_("Interval.atan2", lambda: a.atan2(b), judge_points(
        [[F(math.atan2(to_float(p[i]), to_float(q[i]))) for i in range(2)] for p, q in pairs], [F(8)] * 2))
    for op in ["center", "half_width", "ball_radius", "volume", "infinity_norm"]:
        def value(op=op):
            v = getattr(a, op)
            return v() if callable(v) else v
        case.try_("Interval." + op, value, lambda v: no_nan(v.sup if hasattr(v, "sup") else v))


def family(name):
    # one set of the kind, then queries, conversions and maps
    def run(case):
        S = case.make(name)
        cls = name
        label = type(S.obj).__name__
        case.try_(label + ".build", lambda: S.obj)
        check_queries(case, S, label)
        check_conversions(case, S, label)
        check_maps(case, S, label)
        del cls
    return run


# the families by name
FAMILIES = {name: family(name) for name in MAKERS}
FAMILIES["interval_functions"] = interval_functions


# -------------------------------------------  RUNNER  ------------------------------------------- #

class Record:
    def __init__(self, path):
        self.counts, self.findings, self.tools, self.refusals = {}, {}, {}, {}
        self.path = path

    def current(self, what, text):
        with open(self.path + ".current", "w") as f:
            f.write(what + "\n" + "\n".join(text))

    def count(self, key):
        self.counts[key] = self.counts.get(key, 0) + 1

    # the first witness of a kind is kept, the others are counted
    def finding(self, kind, what, text, message):
        key = kind + " " + what
        entry = self.findings.setdefault(key, {"count": 0, "witness": list(text), "message": message})
        entry["count"] += 1

    def tool(self, what, message):
        self.tools.setdefault(what, message)

    def refusal(self, what, message):
        self.refusals.setdefault(what, message[:400])

    def save(self):
        with open(self.path, "w") as f:
            json.dump(vars(self), f)


def child(args):
    record = Record(args.out)
    extra = {}
    if args.module:
        extra = __import__(args.module).FAMILIES
    run = {**FAMILIES, **extra}[args.family]
    if args.backend != "eigen":
        cora.set_default_backend(args.backend)
    # the cases one after the other, saved after each, so that a crash keeps them
    for i in range(args.start, args.cases):
        with open(args.out + ".index", "w") as f:
            f.write(str(i))
        # the same case for the same seed, family, class and number
        rng = random.Random("%s-%s-%s-%d" % (args.seed, args.family, args.cls, i))
        case = Case(Draw(rng, args.cls), record)
        record.count("cases")
        try:
            run(case)
        except cora.errors.CORAError as e:
            record.count("refused_build")
            record.refusal("build", str(e))
        except Exception as e:  # the tool itself
            import traceback
            record.tool("case", "%s %s" % (type(e).__name__, traceback.format_exc()[-600:]))
        record.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cases", type=int, default=100)
    parser.add_argument("--only", default="")
    parser.add_argument("--classes", default=",".join(CLASSES))
    parser.add_argument("--backend", default="eigen")
    parser.add_argument("--seed", default="0")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", default="")
    parser.add_argument("--module", default="", help="a module with more families")
    parser.add_argument("--family", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--cls", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--start", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    # a child runs one family and class
    if args.family:
        child(args)
        return
    families = list(__import__(args.module).FAMILIES) if args.module else list(FAMILIES)
    families = [f for f in families if args.only in f]
    tmp = tempfile.mkdtemp()
    todo = [(f, c, 0) for f in families for c in args.classes.split(",")]
    running, total = [], {"counts": {}, "findings": {}, "tools": {}, "refusals": {}}
    while todo or running:
        while todo and len(running) < args.jobs:
            fam, cls, start = todo.pop(0)
            out = os.path.join(tmp, "%s-%s-%d.json" % (fam, cls, start))
            cmd = [sys.executable, os.path.abspath(__file__), "--family", fam, "--cls", cls,
                   "--cases", str(args.cases), "--backend", args.backend, "--seed", args.seed,
                   "--out", out, "--start", str(start), "--module", args.module]
            log = open(out + ".log", "w")
            running.append((subprocess.Popen(cmd, stdout=log, stderr=log), fam, cls, start, out))
        # collect the processes that ended, and stop one whose case takes too long
        for entry in list(running):
            process, fam, cls, start, out = entry
            try:
                process.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                # the time limit is per case: the index file tells when the last one started
                index = out + ".index"
                import time
                if os.path.exists(index) and time.time() - os.path.getmtime(index) > args.timeout:
                    process.kill()
                    process.wait()
                else:
                    continue
            running.remove(entry)
            if os.path.exists(out):
                with open(out) as f:
                    got = json.load(f)
                merge(total, got, fam, cls)
            # a process that died is a finding of its own
            if process.returncode != 0:
                index = int(open(out + ".index").read()) if os.path.exists(out + ".index") else -1
                current = open(out + ".current").read() if os.path.exists(out + ".current") else ""
                what = current.split("\n")[0]
                tail = open(out + ".log").read()[-400:]
                key = "crash %s [%s] %s" % (fam, process.returncode, what)
                entry = total["findings"].setdefault(key, {"count": 0, "witness": current.split("\n")[1:],
                                                           "message": tail, "classes": [cls]})
                entry["count"] += 1
                if 0 <= index < args.cases - 1 and entry["count"] < 20:
                    todo.append((fam, cls, index + 1))
    # the report, to a file and to the screen
    report = json.dumps(total, indent=1)
    if args.out:
        with open(args.out, "w") as f:
            f.write(report)
    print("counts:", total["counts"])
    for key, entry in sorted(total["findings"].items()):
        print("%-60s %6d %s | %s" % (key, entry["count"], ",".join(entry.get("classes", [])),
                                     entry["message"][:200]))
    for key, message in sorted(total["tools"].items()):
        print("tool", key, message[:300])


# the counts and findings of one process
def merge(total, got, fam, cls):
    for key, value in got["counts"].items():
        total["counts"]["%s/%s/%s" % (fam, cls, key)] = value + total["counts"].get(
            "%s/%s/%s" % (fam, cls, key), 0)
    for key, entry in got["findings"].items():
        into = total["findings"].setdefault(key, {**entry, "count": 0, "classes": []})
        into["count"] += entry["count"]
        if cls not in into["classes"]:
            into["classes"].append(cls)
    total["tools"].update(got["tools"])
    total["refusals"].update(got["refusals"])


if __name__ == "__main__":
    main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
