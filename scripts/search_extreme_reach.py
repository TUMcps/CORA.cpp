"""search_extreme_reach - the families of search_extreme for reachability and verification

Trajectories are known over the rationals: discrete-time systems with rational maps, the continuous
systems x' = A x + u with a nilpotent or a diagonal A and x1' = a x1^2, x2' = b. A reachable set
that does not hold such a state, and a "verified" that such a state refutes, are findings.

Syntax:
          PYTHONPATH=build/dev python3 scripts/search_extreme.py --module search_extreme_reach
"""

# Authors:       Claude Sonnet 5.6
# Written:       29-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

# ruff: noqa: B007, B023, B905

import decimal
import math
from fractions import Fraction as F

import cora
import numpy as np
from search_extreme import Finding, arr, check_set, dot, finite, fr, to_float


decimal.getcontext().prec = 60
decimal.getcontext().Emax = 10**9
decimal.getcontext().Emin = -(10**9)


def aux_exp(q):
    """e^q of a rational q, to 60 digits."""
    return F((decimal.Decimal(q.numerator) / decimal.Decimal(q.denominator)).exp())


def small_matrix(d, n=2):
    """A system matrix: entries of the class, or ordinary ones with a few of the class."""
    r = d.rng
    A = np.array([[r.choice([0, 0, 1, -1, 2, -3]) / 4 for _ in range(n)] for _ in range(n)])
    if r.random() < 0.5:
        A[r.randrange(n), r.randrange(n)] = d.number(zero=0)
    return A


def points_of(case, S, k=4):
    return S.points[:k]


# every reachable set holds the states of its step
def check_states(case, sets, states, size):
    """sets[k] holds every state of states[k]."""
    for k, (S, pts) in enumerate(zip(sets, states)):
        if pts:
            try:
                check_set(S, pts, size[k], case.rng)
            except Finding as f:
                raise Finding(f.kind, "step %d: %s" % (k, f)) from None


# a specification that a known state refutes
def specs_refuted(case, name, call_verify, make_spec, states):
    """A safe set x_i <= b that a state breaks clearly: neither verify nor check says it holds."""
    pts = [p for group in states for p in group]
    if not pts:
        return
    n = len(pts[0])
    i = case.rng.randrange(n)
    top = max(p[i] for p in pts)
    bound = top - abs(top) / 2 if top != 0 else None
    if bound is None:
        return
    b = to_float(bound)
    if not math.isfinite(b) or abs(top) < F(1, 2**1060):
        return
    a = np.zeros(n)
    a[i] = 1.0
    # neither verify nor check may call it safe
    spec = make_spec(a, b)

    def judge(r):
        ok = r[0] if isinstance(r, tuple) else getattr(r, "verified", r)
        if bool(ok):
            raise Finding("wrong", "%s: x%d <= %r holds, a state has %r" % (name, i, b, to_float(top)))
    case.try_(name, lambda: call_verify(spec), judge)


def safe_spec(a, b):
    return cora.specification.Specification.safe_set(cora.sets.Polytope(a[None, :], np.array([b])))


# discrete-time linear systems, iterated exactly
def linear_dt(case):
    d = case.d
    A = small_matrix(d)
    X0 = case.make("zonotope")
    U = case.make("zonotope", h=1)
    case.text.append("A = %s; sys = cora.dynamics.LinearSysDT(A, 0.5, np.eye(2))" % arr(A))
    if not X0.points or not U.points or not finite(A):
        return
    Aq = [fr(row) for row in A]
    steps = 3
    states, size = [X0.points], [X0.size]
    for _ in range(steps):
        prev = states[-1]
        nxt = [[dot(Aq[i], p) + u[i] for i in range(2)] for p, u in zip(prev, U.points)]
        states.append(nxt)
        size.append([dot([abs(x) for x in Aq[i]], size[-1]) + U.size[i] for i in range(2)])
    # the system and its problem
    sys = cora.dynamics.LinearSysDT(A, 0.5, np.eye(2))
    args = {"initial_set": X0.obj, "t_final": 0.5 * steps, "input_set": U.obj}

    def judge(R):
        check_states(case, list(R.time_point), states, size)
    case.try_("LinearSysDT.reach", lambda: sys.reach(**args), judge)
    specs_refuted(case, "LinearSysDT.check",
                  lambda s: s.check(sys.reach(**args)), safe_spec, states)


# continuous linear systems with a closed-form solution
def linear_ct(case):
    d, rng = case.d, case.rng
    diagonal = rng.random() < 0.5
    h = F(1, 2 ** rng.choice([2, 4, 8]))
    steps = 3
    if diagonal:
        lam = [F(rng.choice([-2, -1, 0, 1]), 2) for _ in range(2)]
        if rng.random() < 0.5:
            v = d.number(zero=0)
            lam[0] = F(v) if math.isfinite(v) else lam[0]
            if not (abs(lam[0]) * h < 100):
                lam[0] = -abs(lam[0])
        A = np.diag([float(x) for x in lam])
    else:
        a = d.number(zero=0)
        if not math.isfinite(a):
            a = 1.0
        A = np.array([[0.0, a], [0.0, 0.0]])
    # the initial and the input set
    X0 = case.make("zonotope")
    U = case.make("zonotope", h=1)
    case.text.append("A = %s; h = %r" % (arr(A), float(h)))
    if not X0.points or not U.points or not finite(A):
        return

    def state(p, u, t):
        if diagonal:
            out = []
            for i in range(2):
                l = F(float(A[i, i]))
                if l == 0:
                    out.append(p[i] + t * u[i])
                    continue
                e = l * t
                if e > 400:
                    return None
                ex = F(0) if e < -800 else aux_exp(e)
                out.append(ex * p[i] + (ex - 1) / l * u[i])
            return out
        # the nilpotent one: a polynomial in t
        a = F(float(A[0, 1]))
        return [p[0] + t * u[0] + a * (t * p[1] + t * t / 2 * u[1]), p[1] + t * u[1]]

    def bound(t):
        if diagonal:
            out = []
            for i in range(2):
                l = F(float(A[i, i]))
                grow = F(3) ** min(400, math.ceil(max(F(0), l * t)))
                out.append(grow * (X0.size[i] + t * U.size[i]))
            return out
        a = abs(F(float(A[0, 1])))
        return [X0.size[0] + t * U.size[0] + a * (t * X0.size[1] + t * t / 2 * U.size[1]),
                X0.size[1] + t * U.size[1]]

    pairs = list(zip(X0.points, U.points))[:6]
    grid = [[s for s in (state(p, u, k * h) for p, u in pairs) if s] for k in range(steps + 1)]
    inner = [[s for s in (state(p, u, (k + F(j, 2)) * h) for p, u in pairs for j in (0, 1, 2)) if s]
             for k in range(steps)]
    # every algorithm of the reach, then verify
    sys = cora.dynamics.LinearSys(A, np.eye(2))
    args = {"initial_set": X0.obj, "t_final": float(steps * h), "input_set": U.obj,
            "time_step": float(h)}
    for alg in ["standard", "wrapping_free", "from_start", "adaptive", "decomposition", "krylov"]:
        kw = dict(args, alg=alg)
        if alg == "adaptive":
            kw.pop("time_step")

        def judge(R, alg=alg):
            if alg != "adaptive":
                check_states(case, list(R.time_point), grid, [bound(k * h) for k in range(steps + 1)])
                check_states(case, list(R.time_interval), inner,
                             [bound((k + 1) * h) for k in range(steps)])
        case.try_("LinearSys.reach(%s)" % alg, lambda kw=kw: sys.reach(**kw), judge)
    specs_refuted(case, "LinearSys.verify", lambda s: sys.verify(**{k: v for k, v in args.items()
                                                                   if k != "time_step"}, specs=[s]),
                  safe_spec, grid)


# discrete-time and continuous nonlinear systems with rational solutions
def nonlinear_dt(case):
    d = case.d
    a = d.number(zero=0)
    b = d.number(zero=0)
    X0 = case.make("zonotope")
    case.text.append("a, b = %r, %r; sys = NonlinearSysDT(lambda x: [a * x[0] * x[0], x[1] + b * x[0]], 2, 0.5)"
                     % (a, b))
    if not X0.points or not finite([a, b]):
        return
    aq, bq = F(a), F(b)
    states, size = [X0.points], [X0.size]
    for _ in range(2):
        states.append([[aq * p[0] * p[0], p[1] + bq * p[0]] for p in states[-1]])
        size.append([abs(aq) * size[-1][0] ** 2, size[-1][1] + abs(bq) * size[-1][0]])
    sys = cora.dynamics.NonlinearSysDT(lambda x: [a * x[0] * x[0], x[1] + b * x[0]], 2, 0.5)
    # both algorithms of the discrete-time reach, then the specification
    for alg in ["linearization", "polynomialization"]:
        R0 = X0.obj if alg == "linearization" else X0.obj.poly_zonotope()
        case.try_("NonlinearSysDT.reach(%s)" % alg,
                  lambda R0=R0, alg=alg: sys.reach(initial_set=R0, t_final=1.0, alg=alg),
                  lambda R: check_states(case, list(R.time_point), states, size))
    specs_refuted(case, "NonlinearSysDT.check", lambda s: s.check(
        sys.reach(initial_set=X0.obj, t_final=1.0)), safe_spec, states)


def nonlinear_ct(case):
# one quadratic state with the solution x0 / (1 - a x0 t)
    d, rng = case.d, case.rng
    a = d.number(zero=0)
    b = d.number(zero=0)
    c = d.vector(2)
    g = np.abs(d.vector(2))
    h = F(1, 2 ** rng.choice([4, 6, 8]))
    steps = 2
    X0 = cora.sets.Zonotope(c, np.diag(g))
    case.text.append("a, b, h = %r, %r, %r; X0 = cora.sets.Zonotope(%s, np.diag(%s)); sys = "
                     "NonlinearSys(lambda x: [a * x[0] * x[0], b + 0 * x[0]], 2)" % (
                         a, b, float(h), arr(c), arr(g)))
    if not finite([a, b], c, g):
        return
    # the states of the corners of X0 at the time points and between them
    aq, bq, cq, gq = F(a), F(b), fr(c), fr(g)
    corners = [[cq[0] + s * gq[0], cq[1] + t * gq[1]] for s in (-1, 0, 1) for t in (-1, 0, 1)]

    def state(p, t):
        den = 1 - aq * p[0] * t
        return None if den <= 0 else [p[0] / den, p[1] + bq * t]
    grid = [[s for s in (state(p, k * h) for p in corners) if s] for k in range(steps + 1)]
    inner = [[s for s in (state(p, (k + F(j, 2)) * h) for p in corners for j in (0, 1, 2)) if s]
             for k in range(steps)]
    size = [abs(cq[0]) + gq[0], abs(cq[1]) + gq[1] + steps * h * abs(bq)]
    for i in range(steps + 1):
        size[0] = max([size[0]] + [abs(s[0]) for s in grid[i]])
    sys = cora.dynamics.NonlinearSys(lambda x: [a * x[0] * x[0], b + 0 * x[0]], 2)
    args = {"initial_set": X0, "t_final": float(steps * h)}
    # fixed and adaptive step sizes, both set representations
    runs = [("linearization", {"time_step": float(h)}), ("polynomialization", {"time_step": float(h)}),
            ("linearization_adaptive", {}), ("polynomialization_adaptive", {})]
    for alg, kw in runs:
        start = X0.poly_zonotope() if "poly" in alg else X0

        def judge(R, alg=alg):
            if "adaptive" not in alg:
                check_states(case, list(R.time_point), grid[:len(R.time_point)],
                             [size] * len(R.time_point))
                check_states(case, list(R.time_interval), inner[:len(R.time_interval)],
                             [size] * len(R.time_interval))
            elif len(R.time_point):
                last = [s for s in (state(p, F(float(args["t_final"]))) for p in corners) if s]
                check_states(case, [R.time_point[-1]], [last], [size])
        case.try_("NonlinearSys.reach(%s)" % alg,
                  lambda alg=alg, kw=kw, start=start: sys.reach(
                      initial_set=start, t_final=args["t_final"], alg=alg, **kw), judge)
    specs_refuted(case, "NonlinearSys.verify", lambda s: sys.verify(
        initial_set=X0, t_final=args["t_final"], specs=[s]), safe_spec, grid)


def step_counts(case):
    """Time horizons and steps far apart: a run must end with an error, not overflow or hang."""
    d = case.d
    t = abs(d.number(zero=0))
    h = abs(d.number(zero=0))
    case.text.append("t_final, time_step = %r, %r" % (t, h))
    if not (math.isfinite(t) and math.isfinite(h) and t > 0 and h > 0 and (t / h > 1e5 or t / h < 1)):
        return
    Z = cora.sets.Zonotope(np.array([1.0, 1.0]), np.eye(2))
    lin = cora.dynamics.LinearSys(np.array([[0.0, 1.0], [-1.0, 0.0]]))
    nl = cora.dynamics.NonlinearSys(lambda x: [x[1], -x[0]], 2)
    dt = cora.dynamics.LinearSysDT(np.eye(2), h)
    for name, call in [("LinearSys.reach", lambda: lin.reach(Z, t_final=t, time_step=h)),
                       ("NonlinearSys.reach", lambda: nl.reach(Z, t_final=t, time_step=h)),
                       ("LinearSysDT.reach", lambda: dt.reach(Z, t_final=t)),
                       ("LinearSys.simulate", lambda: lin.simulate(x0=np.ones(2), t_final=t))]:
        case.try_("%s(steps)" % name, call)


FAMILIES = {"linear_dt": linear_dt, "linear_ct": linear_ct, "nonlinear_dt": nonlinear_dt,
            "nonlinear_ct": nonlinear_ct, "step_counts": step_counts}

# ----------------------------------------  END OF CODE  ----------------------------------------- #
