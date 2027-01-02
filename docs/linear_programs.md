# Linear programs

Many operations on sets solve small linear programs with CORA++'s own solver (`cora.linprog`); this page
says when the answers are checked, how to plug in a solver of your own, and where an answer is used
without a check.

## The check

`linprog` can check every answer in exact rational arithmetic: a bound, a point, "apart" and "empty" are
kept only where the check proves them. The setting (`with cora.linprog_check("on"):`,
`LinProgCheckScope` in C++, `cora.set_default_linprog_check`, `CORACPP_LINPROG_CHECK`) is

| setting | answers are checked |
|---|---|
| `"auto"` (default) | on the backend `lean`, for badly scaled data, and with a solver of your own |
| `"on"` | always, except at the sites below |
| `"off"` | never |

## A solver of your own

A solver (HiGHS, Gurobi, ...) is a function `solve(lp, costs)` that returns one answer per cost: the point
and the multipliers of the rows in the Lagrangian
`f'x + dual_ineq'(Aineq x - bineq) + dual_eq'(Aeq x - beq)`, `dual_ineq >= 0`.

```python
def solve(lp, costs):            # lp: n, Aineq, bineq, Aeq, beq, lb, ub
    out = []
    for f in costs:
        ...                      # call your solver
        out.append(cora.LinProgResult("optimal", x, dual_ineq, dual_eq))    # or ("infeasible")
    return out

with cora.linprog_solver(solve):     # or cora.set_linprog_solver(solve) for the whole thread
    ...
```

In C++: `LinProgSolverScope own(solve);` or `set_linprog_solver(solve);`.

- The answers are only proposals. Each one is checked exactly on every backend, and the built-in solver
  answers where the check does not confirm it. A wrong solver costs time, not soundness.
- Without multipliers few answers are confirmed.
- The built-in solver stays in use under `"off"`, at the sites below, and on threads that a computation
  starts itself (`NeurNetContrSys.verify`).
- The bit-for-bit tests behind the certificates run with the built-in solver.

## Where an answer is used without a check

These sites ask for the answer as it is (`linprog(lp, false)`), on `lean` too. None of them turns a wrong
answer into a proof; `tests/global/test_linear_program_sites.py` keeps the list complete.

| site (`src/`) | what the answer is | why that is safe |
|---|---|---|
| `global/priv_linprog_certify.cpp` | multipliers of an empty program | the emptiness is proved from them in exact arithmetic |
| `global/priv_milinprog_relax.cpp` | the relaxation of a branch | up to the solver's tolerance; a branch is dropped only if its least violation is clearly positive |
| `dynamics/linear_sys/falsify/private/priv_falsify_solve.cpp` | a candidate trajectory | the simulation judges it |
| `dynamics/linear_sys/private/priv_verify_ra_geometry.cpp` | distances to the sets of a specification | they choose where to refine; "verified" comes from the sound reachable set, "falsified" from a checked witness; "empty" refuses an unsafe set |
| `dynamics/linear_sys/private/priv_verify_ra_zonotope.cpp` | a candidate witness | clamped to the unit box, then checked by the sound pass |
| `dynamics/linear_sys_dt/private/priv_conform_proved.cpp` | factors that explain a measurement | checked in exact arithmetic |
| `dynamics/linear_sys_dt/private/priv_conform_strategies.cpp` | parameters to start from | the cost of each is evaluated |
| `dynamics/linear_sys_dt/private/priv_conform_white.cpp` | the conformant sets of least cost | up to the solver's tolerance; `priv_conform_proved` proves the conformance |
| `dynamics/linear_sys_dt/simulate_constrained.cpp` | factors of one simulated trajectory | a simulation, no enclosure |
| `sets/con_zonotope/contains.cpp` | a normal of the set for "sampling:dual" | only a direction to test; "no" follows from the supports of both sets along it |
| `sets/con_zonotope/interval_cert.cpp` | multipliers of the bounds | every choice of multipliers gives a sound bound |
| `sets/con_zonotope/private/priv_containment_ah.cpp` | the matrices that show a containment | `contains` by "approx" answers up to its tolerance on every backend |
| `sets/con_zonotope/private/priv_exact_factors.cpp` | factors of a point | repaired and checked in exact arithmetic |
| `sets/con_zonotope/private/priv_held.cpp` | a map between the factors of two sets | the containment is proved from it in exact arithmetic |
| `sets/con_zonotope/private/priv_walk_points.cpp` | the boundary along a random direction | samples, up to the solver's tolerance |
| `sets/level_set/private/priv_fit.cpp` | the coefficients of a polynomial | the points are on the right side up to the solver's tolerance; the level set of a polynomial zonotope comes from samples and claims no enclosure |
| `sets/polytope/private/priv_contains_within.cpp` | whether a point is within a distance of a set | `contains` answers up to its tolerance on every backend |
| `sets/polytope/private/priv_full_dim.cpp` | a point with slack in every row | checked in exact arithmetic where the check is on |
| `sets/polytope/private/priv_hull.cpp` | the weights of a point in a hull | checked in exact arithmetic where the check is on |
| `sets/spectra_shadow/private/priv_exact_shadow.cpp` | a point near the middle of a set | a hint for an exact proof |
| `sets/zonotope/boundary_point.cpp` | the step to the boundary | a point, up to the solver's tolerance |
| `sets/zonotope/is_intersecting.cpp` | a direction that separates two sets | "apart" is proved from it with directed rounding |
| `sets/zonotope/mink_diff.cpp` | the scales of the generators | up to the solver's tolerance, a limit of the operation |
| `sets/zonotope/private/priv_containment_sadraddini_tedrake.cpp` | the least scaling that contains a set | `contains` answers up to its tolerance on every backend |
| `sets/zonotope/private/priv_gain_alamo_volume.cpp` | the gain of an observer | the enclosure holds for every gain |
| `sets/zonotope/private/priv_scale_lp.cpp` | the scales of a template | enlarged until the containment is proved with directed rounding, where the check is on |
| `sets/zonotope/private/priv_under_approx.cpp` | the scales and maps of a smaller zonotope | the result is proved inside the set, where the check is on |
| `sets/zonotope/reduce_sadraddini.cpp` | a template of generators | it is scaled by `priv_scale_lp` afterwards |
