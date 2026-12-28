# Naming

CORA.cpp names things the way C++ and Python name them, and it keeps the meaning of CORA's names.
A reader of CORA finds every function under the snake_case form of its CORA name. A few names are
changed, and the reasons are listed below.

## Rules

`tests/global/test_coding_conventions.py` checks these rules.

- **Classes and other types** are PascalCase: `Zonotope`, `LinearSys`, `ReachSet`, `BackendScope`.
- **Functions, methods, arguments, variables and files** are snake_case:
  - `support_function`, `rand_point`, `time_step`;
  - one operation per file, named after the operation (`src/sets/zonotope/rand_point.cpp`);
  - folders are snake_case too (`sets/`, `linear_sys/`).
- **Systems:** `Dynamics` is the base of every system, `ContDynamics` of those in continuous time and
  `DiscDynamics` of those in discrete time. A class takes `DT` only when a continuous-time system
  has the same name (`LinearSys` and `LinearSysDT`, `NonlinearSys` and `NonlinearSysDT`); a system
  that exists in discrete time only has no suffix (`LinearARX`, `NonlinearARX`). CORA's
  `contDynamics` also covers discrete time (docs/cora-differences.md).
- **Private members** end in an underscore: `c_`, `G_`.
- **Constants** are `kName`: `kInf`, `kClassId`.
- **Enumerators** are snake_case: `Error::dimension_mismatch`, `SpecType::unsafe_set`.
- **Auxiliary functions** of a file are `aux_*`, private functions of a class folder `priv_*`
  (as in CORA's `private/`). An unchecked implementation is `<operation>_impl`. CORA writes it
  with a trailing underscore, as in `supportFunc_`.
- **The CORA tag:** every operation file, and every public header of a set, system, network or
  specification, ends its header with one of two lines:
  - `// CORA: <path>.m`, the CORA file it implements;
  - `// CORA.cpp only: <reason>`, if CORA has no such file.
- **One meaning per name** (#163): `ball_radius()` is the radius of the ball around the center
  that encloses the set (CORA's `radius`), on every set; `half_width()` is an interval's half-width
  per dimension (CORA's `rad`); `semi_axes(i)` is an ellipsoid's semi-axes (CORA's `radius(E, i)`).
- **Python** uses the C++ names. Sets have properties (`Z.center`, `Z.generators`, `Z.dim`), and
  options are keyword arguments with the same names as the fields of the C++ structs.
- **Overrides:** a method of a `ContSet` subclass accepts every argument that `ContSet`'s method
  accepts (it may add keyword arguments with defaults); `tests/python/test_stubs.py` checks it by
  type-checking the stubs with mypy.
- **One selector name:** `method` names every algorithm selector, whatever CORA calls it (`type`,
  `mode`, `alg`, `method`): `contains`, `is_intersecting`, `mink_diff`, `compact`,
  `reduce`, `rescale`, the conversions, and every Ellipsoid operation. `type` stays only where
  CORA names the kind of question: `representsa(type)`, the order of `norm(type, method)`,
  `rand_point(num_samples, type, rng)` and `round(type)`. The option values are CORA's strings.
- **One predicate signature:** `contains` and `is_intersecting` take `(S, method, tol)` on every
  class, with `method` "exact" or "approx" (CORA's types). A class with one algorithm validates
  the method and ignores it. Where `method` has a default it is "exact"; the older `(S, tol)` form
  stays beside `(S, method, tol)` on the classes that had no method.
- **One answer for points:** `S.contains(p)` takes points (..., N, n) or one point (n) and answers a
  `Mask` of one flag per point, (..., N), 0-d for one point, in every class (`ContSet::contains`
  asks the class; one without point containment raises `Error::noops`). Python returns a bool
  array of that shape (a bool for one point); `S.contains(p).all()` and `p in S` ask for all
  points.
- **Masks:** a predicate of points or of a batch of sets answers a `Mask` (one flag per point or
  member, of the batch shape; NumPy semantics: its bool is allowed for exactly one member, for more
  use `all()` or `any()`). In Python it is a bool for one set and a bool array for a batch.
- **Kept CORA spellings:** `isequal`, `isnan` and `representsa` keep CORA's run-together spelling
  against `is_intersecting`, `is_bounded`, `is_full_dim` and `is_empty`: they name the function of
  the same name in CORA, which the file headers cite, and renaming them would break that lookup.
- **Constructors and factories:** `empty(n)`, `inf(n)` and `origin(n)` take the dimension, with no
  default; `Interval::unbounded(n)` is the unbounded interval (`inf` is its lower bound), and
  `generate_random(rng, dimension, center, ...)` takes the center third on every class.
- **`reduce`:** `reduce(order, method)` of the constrained zonotope and the bundle, and
  `reduce(method, order)` of the zonotope, take CORA's method strings; for 'adaptive' the order is the
  share of the box. `reduce_idx`, `reduce_meth_e` and `reduce_under_approx` have other arguments or
  results and are functions only.
- **`norm`:** `norm(Tensor::Norm type, method)` on every class; Python takes 1, 2, inf or 'fro'.
- **Python-only names:** `Interval.power_of`, `rdivide_of` and `Taylm.rdivide_of` (the static
  forms of `power` and `rdivide` with the operand first) and `Polytope.center_by` (C++ `center(method)`, as `center` is a property)
  are kept; a polynomial zonotope's `c`, `G`, `GI`, `E` and `id` are aliases of `center`,
  `generators`, `independent_generators`, `exponents` and `ids`.
- **Conversions:** one spelling per arrow, the constructor of the target, `Zonotope(P, method)`,
  `Polytope(Z)`, `Ellipsoid(C, method)`; the member of the source (`P.zonotope(method)`, CORA's
  `zonotope(P)`) stays and the constructor forwards to it. Every arrow that CORA defines has the
  constructor; those CORA computes by an algorithm that is not ported (into `PolyZonotope` from
  the other classes except `Ellipsoid`, and `Polytope(PolyZonotope)`, `Ellipsoid(PolyZonotope)`) raise
  `Error::not_supported` and name the CORA file.
- **Options** have the same names in C++ (struct fields) and in Python (keywords):
  - `time_step`, `t_final`, `taylor_terms`, `zonotope_order`;
  - the problem: `initial_set`, `input_set`, `initial_state`, `input`.
  - `generate_random` of every class takes `rng` first, then CORA's name-value options
    (`'Dimension'` is `dimension`, `'NrGenerators'` is `nr_generators`) as optional arguments with
    CORA's defaults.
  - The CORALean oracle's JSON protocol keeps CORA's keys (`timeStep`, `tFinal`, ...), and so do
    the benchmark data files.

## CORA, C++, Python

| CORA (MATLAB) | C++ | Python |
|---|---|---|
| `contSet` | `ContSet`, type-erased `Set` | `cora.sets.ContSet` (subclass it) |
| `contDynamics` | `Dynamics`, with `ContDynamics` (continuous time) and `DiscDynamics` (discrete time) | `cora.dynamics.Dynamics`, `ContDynamics`, `DiscDynamics` |
| `zonotope(c, G)` | `Zonotope(c, G.T)`: one generator per row | `cora.sets.Zonotope(c, G.T)` |
| `matZonotope(C, G)` | `Zonotope::matrix(C, G)`, G (h, rows, cols) | `cora.sets.Zonotope.matrix(C, G)` |
| `matPolytope(V)`, `V` (rows, cols, p) | `Polytope::matrix(V)`, `V` (p, rows, cols); `vertex_matrices`, `stacked` (CORA's `polytope(matP)`) | `cora.sets.Polytope.matrix(V)` |
| `partition(I, segments)`, `partition(dividers)`; cells 1..N, 0 outside | `dynamics::Partition`, cells 0..N-1, -1 outside; `intersectingCells(..., 'subscripts')` is the field `segments` of the result | `cora.dynamics.Partition` |
| `M * Z` | `M * Z`, `matmul(M, Z)` | `M @ Z` (`*` is for numbers) |
| `interval(inf, sup)` | `Interval(inf, sup)` | `cora.sets.Interval(inf, sup)` |
| `fullspace(n)`, `fullspace.Inf(n)` | `Fullspace(n)`, `Fullspace::inf(n)` | `cora.sets.Fullspace(n)`, `cora.sets.Fullspace.inf(n)` |
| `intervalMatrix` | `Interval` of matrix bounds | `cora.sets.Interval.matrix(inf, sup)` |
| `interval(inf, sup)` of matrix bounds | `Interval` of matrix bounds | `cora.sets.Interval.matrix(inf, sup)` |
| `intervalMatrix(C, D)`, `intervalMatrix(C)` | `Interval::from_center_delta(C, D)`, `Interval::matrix(C, C)` | `cora.sets.Interval.from_center_delta(C, D)`, `cora.sets.Interval.matrix(C, C)` |
| `abs(A)`, `center(A)`, `infimum(A)`, `contains(A, M, type, tol)` | `A.abs().sup()`, `A.center()`, `A.infimum()`, `A.contains(M, method, tol)` | `A.abs().sup`, `A.center`, `A.inf`, `A.contains(M, method, tol)` |
| `mtimes(A, B)`, `A * B` | `A.matmul(B)`, `A * B`, `M * A`, `A * M`, `s * A`, `A * Z` | `A @ B`, `M @ A`, `A @ M`, `s * A`, `A @ Z` |
| `mpower(A, k)`, `dim(A, rc)` | `A.matrix_power(k)`, `A.dim(rc)` | `A.matrix_power(k)` (`A ** k` is elementwise) |
| `plus(A, B)`, `A + B` | `A.plus(B)`, `A + B`, `A + M`, `M + A`, `A + s`, `s + A` | `A + B`, `A + M`, `s + A`, `A.plus(B)` |
| `powers(A, N, k, P)` | `mat_exp::powers(A, N)`, `mat_exp::powers(A, N, k, P)` | `cora.dynamics.mat_exp.powers(A, N, k, P)` (a list, `[i]` of order `k + i`) |
| `expm(A, ...)`, `expmInd`, `expmMixed`, `dependentTerms`, `exponentialRemainder` of an `intervalMatrix` | `mat_exp::expm(A, ...)`, `mat_exp::expm_independent`, `mat_exp::expm_mixed`, `mat_exp::dependent_terms`, `mat_exp::exponential_remainder` | `cora.dynamics.mat_exp.expm(A, ...)` and the same names |
| `rad(A)`, `supremum(A)` | `A.half_width()`, `A.supremum()` | `A.half_width`, `A.sup` |
| `representsa(A, type, tol)`, `volume(A)`, `vertices(A)` | `A.representsa(type, tol)`, `A.volume()`, `A.vertex_matrices()` | the same |
| `infNorm(A)`, `norm(A, type)` | `A.infinity_norm()`, `A.norm(type)` | the same |
| `exactSquare(A)`, `generateRandom` | `A.exact_square()`, `Interval::generate_random_matrix(rng, ...)` | the same |
| `Z.c`, `center(Z)` | `Z.center()` | `Z.center` |
| `Z.G`, `generators(Z)` | `Z.generators()` | `Z.generators` |
| `dim(S)` | `S.dim()` | `S.dim` |
| `I.inf`, `I.sup`, `rad(I)`, `radius(I)` | `I.inf()`, `I.sup()`, `I.half_width()`, `I.ball_radius()` | `I.inf`, `I.sup`, `I.half_width`, `I.ball_radius()` |
| `supportFunc(S, d, type)` | `S.support_function(d, type)` with 'upper' (default) or 'lower', `S.support_function_range(d)`; `S.support_function(d, type, method, splits)` of the polynomial zonotopes | the same |
| `[val, x, fac] = supportFunc(S, d, type)` | `S.support_vector(d, type)` with the fields `value`, `x` and `factors`; no polynomial zonotope | the same |
| `randPoint(S, N, type)` | `S.rand_point(num_samples, rng)`, `Z.rand_point(num_samples, type, rng)`; `S.rand_point()` is one point of a fresh `Rng(kSeed)`; `S.rand_point("all")`; `randPoint(S, N, 'gaussian', pr)` is `S.rand_point_gaussian(num_samples, pr, rng)` | `S.rand_point(num_samples, type, rng=rng)`, `S.rand_point()`, `S.rand_point("all")`, `S.rand_point_gaussian(num_samples, pr)` |
| `[res, S2] = representsa(S, type, tol)` | `S.representsa(type, tol)`; `S.representsa_as(type, tol)` is `S2`, none where `res` is false | the same |
| `interval(S)` | `S.interval()` | `S.interval()` |
| `project(S, dims)` | `S.project(dims)` | `S.project(dims)` |
| `vertices(S)` | `S.vertices()` | `S.vertices()` |
| `display(S)` | `S.display()`, `std::cout << S` | `repr(S)`, `print(S)` |
| `mtimes(M, Z)`, `M * Z` | `Z.linear_map(M)`, `M * Z` | `Z.linear_map(M)`, `M @ Z` |
| `plus(S1, S2)`, `S1 + S2` | `plus(S1, S2)`, `S1 + S2` | `cora.sets.plus`, `S1 + S2` |
| `and(S1, S2)`, `S1 & S2` | `intersect(S1, S2)`, `S1 & S2` | `cora.sets.intersect`, `S1 & S2` |
| `or(S1, S2)`, `S1 \| S2` | `unite(S1, S2)`, `S1 \| S2` | `cora.sets.unite`, `S1 \| S2` |
| `convHull(S1, S2)` | `convex_hull(S1, S2)` | `cora.sets.convex_hull` |
| `cartProd(S1, S2)` | `cart_prod(S1, S2)` | `cora.sets.cart_prod` |
| `contains(S1, S2, type, tol)` | `contains(S1, S2, tol)`, `I.contains(p, tol)` (a `Mask`, one flag per point) | `cora.sets.contains`, `I.contains(p)` (a bool array), `p in I` (one bool) |
| `isIntersecting(S1, S2, type, tol)` | `is_intersecting(S1, S2, tol)` | `cora.sets.is_intersecting` |
| `reduce(Z, 'girard', order)` | `Z.reduce(order)` | `Z.reduce(order)` |
| `isBounded(S)`, `isFullDim(S, tol)` | `S.is_bounded()`, `S.is_full_dim(tol)` | `S.is_bounded()`, `S.is_full_dim(tol)` |
| `enlarge(S, factor)` | `S.enlarge(factor)` | `S.enlarge(factor)` |
| `minus(S, p)`, `minus(p, S)` | `S.minus(p)`, `ContSet::minus(p, S)` | `S.minus(p)` |
| `minkDiff(S, S2, type)` | `S.mink_diff(S2, method)` | `S.mink_diff(S2, method)` |
| `mldivide(P, S)` | `P.set_difference(S)` (all pieces) | `P.set_difference(S)` |
| `isequal(S1, S2, tol)`, `eq`, `ne` | `isequal(S1, S2, tol)`, `eq`, `ne`, `S1 == S2` | `cora.sets.isequal`, `S1 == S2` |
| `decompose(S, blocks)` | `S.decompose(blocks)` (0-based, inclusive) | `S.decompose(blocks)` |
| `projectHighDim(S, N, proj)` | `S.project_high_dim(N, proj)` | `S.project_high_dim(N, proj)` |
| `lift(S, N, proj)` | `S.lift(N, proj)` | `S.lift(N, proj)` |
| `norm(S, type, mode)` | `S.norm(type, method)` | `S.norm(type, method)` |
| `enclose(S1, S2)`, `enclose(Z, M, Zplus)` | `S1.enclose(S2)`, `Z.enclose(M, Zplus)` | `S1.enclose(S2)`, `Z.enclose(M, Zplus)` |
| `projectOnHyperplane(S, hyp)` | `S.project_on_hyperplane(c, d)` (the constraint) | `S.project_on_hyperplane(c, d)` |
| `contSet.generateRandom(...)` | `ContSet::generate_random(rng, dimension, admissible)` | `cora.sets.generate_random(rng, dimension, admissible)` |
| `and_`, `contains_`, `isIntersecting_` | `detail::intersect_impl`, `contains_impl`, `is_intersecting_impl` | - |
| `abs(Z)`, `box(Z)` | `Z.abs()`, `Z.box()` | `Z.abs()`, `Z.box()` |
| `compact(Z, method, tol)` | `Z.compact(method, tol)` | `Z.compact(method, tol)` |
| `cartProd(Z, S)` | `Z.cart_prod(S)`, `Zonotope::cart_prod(p, Z)` | `Z.cart_prod(S)` |
| `enclose(Z, Z2)` | `Z.enclose(Z2)` | `Z.enclose(Z2)` |
| `convHull(Z, S)` | `Z.convex_hull(S)` | `Z.convex_hull(S)` |
| `and(Z, S, method)` | `Z.intersect(S, method)` | `Z.intersect(S, method)` |
| `constrSat(Z, C, d)` | `Z.constraints_satisfied(C, d)` | `Z.constraints_satisfied(C, d)` |
| `cubMap(Z, T, ind)`, `cubMap(Z, Z2, Z3, T, ind)` | `Z.cubic_map(T, ind)`, `Z.cubic_map(Z2, Z3, T, ind)` | `Z.cubic_map(...)` |
| `dH2box(Z, method)` | `Z.hausdorff_distance_to_box(method)` | `Z.hausdorff_distance_to_box(method)` |
| `dominantDirections(Z, l1, l2)` | `Z.dominant_directions(l1, l2)` | `Z.dominant_directions(l1, l2)` |
| `contains(Z, S, method, tol)` | `Z.contains(S, method, tol)` | `Z.contains(S, method, tol)`, `p in Z` |
| `conZonotope(c, G, A, b)`, `conZonotope(Z)`, `conZonotope(Z, A, b)` | `ConZonotope(c, G, A, b)`, `ConZonotope(Z)`; for a matrix `Z = [c G]`: `ConZonotope(c, G, A, b)` with `c = Z(:, 1)` and `G = Z(:, 2:end)'` (the generators are rows) | `cora.sets.ConZonotope(c, G, A, b)` |
| `conZonotope.empty(n)` | `ConZonotope::empty(n)` | `cora.sets.ConZonotope.empty(n)` |
| `zonoBundle(list)`, `zB.Z`, `zB.parallelSets` | `ZonoBundle(zonotopes)`, `zB.zonotopes()`, `zB.parallel_sets()` | `cora.sets.ZonoBundle(zonotopes)`, `zB.zonotopes`, `zB.parallel_sets` |
| `zonoBundle.empty(n)`, `conZonotope(zB)` | `ZonoBundle::empty(n)`, `zB.con_zonotope()` | `cora.sets.ZonoBundle.empty(n)`, `zB.con_zonotope()` |
| `conIntersect(cZ, cZ2, M)` | `cz.con_intersect(cz2, M)` | `cz.con_intersect(cz2, M)` |
| `intersectStrip(cZ, C, phi, y, method)` | `cz.intersect_strip(C, phi, y, method)` | `cz.intersect_strip(C, phi, y, method)` |
| `approximateBoundsWithGPU(...)` | `ConZonotope::approximate_bounds(c, G, A, b, dr, num_union_const, options)` | `cora.sets.ConZonotope.approximate_bounds(...)` |
| `polytope(V)`, `polytope(A, b)`, `polytope(A, b, Ae, be)`, `polytope(I)` | `Polytope(V)`, `Polytope(A, b)`, `Polytope(A, b, Ae, be)`, `Polytope(I)` | `cora.sets.Polytope(V)`, `cora.sets.Polytope(A, b, Ae, be)`, `cora.sets.Polytope(I)` |
| `polytope.empty(n)`, `polytope.Inf(n)` | `Polytope::empty(n)`, `Polytope::inf(n)` | `cora.sets.Polytope.empty(n)`, `cora.sets.Polytope.inf(n)` |
| `enclosePoints(P, points)` | `Polytope::enclose_points(points)` | `cora.sets.Polytope.enclose_points(points)` |
| `constraints(P)` | `P.constraints()` | `P.constraints()` |
| `center(P, method)` | `P.center(method)` | `P.center` (Chebyshev), `P.center_by(method)` |
| `compact(P, method, tol)` | `P.compact(method, tol)` | `P.compact(method, tol)` |
| `conZonotope(P, method, box)` | `P.con_zonotope(method, box)` | `P.con_zonotope(method, box)` |
| `and(P, S)` | `P.intersect(S, tol)` | `P.intersect(S, tol)` |
| `cartProd(P, S)` | `P.cart_prod(S)` | `P.cart_prod(S)` |
| `convHull(P, S)`, `enclose(P, P2)` | `P.convex_hull(S)`, `P.enclose(P2)` | `P.convex_hull(S)`, `P.enclose(P2)` |
| `hausdorffDist(P, S)` | `P.hausdorff_distance(S)` | `P.hausdorff_distance(S)` |
| `polygon(V)`, `polygon(S)`, `polygon.empty(2)` | `Polygon(V)` (rows, NaN rows between regions), `Polygon({P1, P2})` (convex pieces), `Polygon(S)`, `Polygon::empty()` | `cora.sets.Polygon(V)`, `cora.sets.Polygon([P1, P2])`, `cora.sets.Polygon(S)`, `cora.sets.Polygon.empty()` |
| `splitIntoConvexSets(pgon)`, `triangulation(pgon)`, `volume(pgon)` | `pgon.split_into_convex_sets()`, `pgon.triangulation()`, `pgon.volume()` | the same |
| `subtract(pgon, S)`, `pgon \ S`, `linComb(pgon, S)` | `pgon.set_difference(S)`, `pgon.linear_combination(S)` | the same |
| `ellipsoid(Q, q, TOL)`, `ellipsoid.empty(n)` | `Ellipsoid(q, Q, tol)` (the center first), `Ellipsoid(Q)`, `Ellipsoid::empty(n)` | `cora.sets.Ellipsoid(q, Q, tol)`, `cora.sets.Ellipsoid(Q)`, `cora.sets.Ellipsoid.empty(n)` |
| `radius(E, i)`, `radius(E)` | `E.semi_axes(i)`, `E.ball_radius()` | `E.semi_axes(i)`, `E.ball_radius()` |
| `E.Q`, `E.q`, `E.TOL`, `generators(E)`, `ellipsoidNorm(E, p)` | `E.Q()`, `E.q()`, `E.tol()`, `E.generators()`, `E.ellipsoid_norm(p)` | `E.Q`, `E.q`, `E.tol`, `E.generators()`, `E.ellipsoid_norm(p)` |
| `isBigger(E1, E2)`, `isBadDir(E1, E2, L)` | `E1.is_bigger(E2)`, `E1.is_bad_dir(E2, L)` | the same |
| `ellipsoid.enclosePoints(P, method)` | `Ellipsoid::enclose_points(P, method)` | `cora.sets.Ellipsoid.enclose_points(P, method)` |
| `intersectStrip(E, C, phi, y, sigma_sq_prev, method)` | `E.intersect_strip(C, phi, y, sigma_sq_prev)`, with a `StripMeasurement` for `phi` (the method of Liu) | `E.intersect_strip(C, phi, y, sigma_sq_prev, method)`, a dict `{V, bar_V}` for `phi` |
| `capsule(c, g, r)`, `capsule(c)` | `Capsule(c, g, r)`, `Capsule(c)` | `cora.sets.Capsule(c, g, r)` |
| `capsule.empty(n)`, `capsule.origin(n)`, `capsule.enclosePoints(P)` | `Capsule::empty(n)`, `Capsule::origin(n)`, `Capsule::enclose_points(P)` | `cora.sets.Capsule.empty(n)`, `.origin(n)`, `.enclose_points(P)` |
| `contains_(C, S)`, `isIntersecting_(C, S)`, `convHull_(C, S)`, `isequal(C, S)` | `C.contains(S, tol)`, `C.is_intersecting(S, tol)`, `C.convex_hull(S)`, `C.isequal(S, tol)` | the same, `p in C`, `C == S` |
| `mtimes(M, C)`, `lift_(C, N, proj)` | `C.linear_map(M)`, `M * C`, `C.lift(N, dims)` | `M @ C`, `C.linear_map(M)`, `C.lift(N, dims)` |
| `spectraShadow(A)`, `spectraShadow(A, c, G)` (`A = [A0, A1, ...]`, generators as columns) | `SpectraShadow(A)`, `SpectraShadow(A, c, G.T)` with the matrices stacked, `(m + 1, k, k)` | `cora.sets.SpectraShadow(A, c, G.T)` |
| `spectraShadow({B, C})`, `generateESumRep(S)` | `SpectraShadow::from_existential(B, C)`, `S.existential()` | `cora.sets.SpectraShadow.from_existential(B, C)`, `S.existential()` |
| `spectraShadow(S)` (interval, zonotope, conZonotope, zonoBundle, polytope, ellipsoid, capsule) | `SpectraShadow(S)`, `S.spectra_shadow()` | the same |
| `zonotope(S)`, `polytope(S,'outer',splits)`, `conZonotope(S)`, `supportFunc(S,d,'upper')`, `contains(S,p)`, `[res,X] = isFullDim(S)`, `randPoint(S,N,type)` | `S.zonotope()`, `S.polytope("outer", splits)`, `ConZonotope(S)`, `S.support_function(d)`, `S.contains(p)`, `S.is_full_dim_subspace()`, `S.rand_point(N, type)` | the same |
| `spectraShadow.Inf(n)`, `spectraShadow.empty(n)`, `S1 & S2`, `S1 \| S2`, `cartProd_`, `convHull_`, `M * S` | `SpectraShadow::inf(n)`, `::empty(n)`, `S1.intersect(S2)`, `S1.unite(S2)`, `S1.cart_prod(S2)`, `S1.convex_hull(S2)`, `S.linear_map(M)` | the same |
| `probZonotope(Z, G, gamma)` (generators as columns) | `ProbZonotope(Z, G.T, gamma)`, `ProbZonotope::from_covariance(Z, Sigma, gamma)` | `cora.sets.ProbZonotope(Z, G.T, gamma)`, `.from_covariance(Z, Sigma, gamma)` |
| `mean(pZ)`, `sigma(pZ)`, `center(pZ)`, `generators(pZ)` | `P.mean()`, `P.sigma()`, `P.center()`, `P.generators()` | `P.mean`, `P.sigma`, `P.center`, `P.generators` |
| `sup(pZ, m)`, `max(pZ, m)`, `mtimes(M, pZ)` | `P.sup_norm(m)`, `P.max_density(m)`, `P.linear_map(M)`, `M * P` | `P.sup_norm(m)`, `P.max_density(m)`, `M @ P` |
| `enclosingProbability(pZ, m, dims)`, `pyramid(pZ, mArray, P)` | `P.enclosing_probability(m, dims)`, `P.pyramid(m_array, Q)` | the same, `(X, Y, P)` arrays |
| `boundaryPoint(Z, dir, start)` | `Z.boundary_point(dir, start)` | `Z.boundary_point(dir, start)` |
| `linComb(Z1, Z2)` | `Z.linear_combination(Z2)` | `Z.linear_combination(Z2)` |
| `zonotope.generateRandom` | `Zonotope::generate_random(rng, dimension, center, nr_generators, distribution)` | `cora.sets.Zonotope.generate_random` |
| `interval.generateRandom` | `Interval::generate_random(rng, dimension, center, max_radius)` | `cora.sets.Interval.generate_random` |
| `interval.Inf(n)` | `Interval::unbounded(n)` | `cora.sets.Interval.unbounded(n)` |
| `cat(dim, I1, I2)` | `Interval::cat(dim, {I1, I2})` | `cora.sets.Interval.cat(dim, [I1, I2])` |
| `horzcat(I1, I2)` | `Interval::horzcat({I1, I2})` | `cora.sets.Interval.horzcat([I1, I2])` |
| `interval.empty(n)` | `Interval::empty(n)` | `cora.sets.Interval.empty(n)` |
| `interval.enclosePoints(P)` | `Interval::enclose_points(P)` | `cora.sets.Interval.enclose_points(P)` |
| `isFullDim(I)` | `I.is_full_dim()` | `I.is_full_dim()` |
| `isequal(I, S, tol)` | `I.isequal(S, tol)` | `I.isequal(S, tol)` |
| `le(I1, I2)`, `I1 <= I2` | `I.less_equal(I2)`, `I <= I2` | `I.less_equal(I2)`, `I <= I2` |
| `lt(I1, I2)`, `I1 < I2` | `I.less(I2)`, `I < I2` | `I.less(I2)`, `I < I2` |
| `minus(I, S)`, `I - S` | `I.minus(S)`, `I - S`, `v - I` | `I.minus(S)`, `I - S`, `v - I` |
| `mrdivide(I, d)`, `I / d` | `I.divide(d)`, `I / d` | `I.divide(d)`, `I / d` |
| `kron(I1, I2)` | `I.kron(I2)`, `Interval::kron(A, I)` | `I.kron(I2)`, `I.kron(A, left=True)` |
| `mpower(I, k)` | `I.matrix_power(k)` | `I.matrix_power(k)` |
| `max(I, Y)`, `min(I, Y)` | `I.max(Y)`, `I.min(Y)`, `I.max()` (the bound) | the same |
| `minkDiff(I, S, type)` | `I.mink_diff(S, method)` | `I.mink_diff(S, method)` |
| `or(I, S)` | `I.unite(S)` | `I.unite(S)` |
| `norm_(I, type)` | `I.norm(type)` | `I.norm(type)` |
| `lift_(I, N, proj)` | `I.lift(N, dims)` | `I.lift(N, dims)` |
| `enclosePoints(P)`, `lift_(fs, N, dims)`, `mtimes(M, fs)` | `Fullspace::enclose_points(P)`, `F.lift(N, dims)`, `F.linear_map(M)`, `M * F` | `cora.sets.Fullspace.enclose_points(P)`, `F.lift(N, dims)`, `F.linear_map(M)`, `M @ F` |
| `interval.origin(n)` | `Interval::origin(n)` | `cora.sets.Interval.origin(n)` |
| `log(I)` | `I.log()` | `I.log()` |
| `emptySet(n)`, `emptySet.empty(n)` | `EmptySet(n)`, `EmptySet::empty(n)` | `cora.sets.EmptySet(n)`, `cora.sets.EmptySet.empty(n)` |
| `isBounded(E)`, `isFullDim(E)` | `E.is_bounded()`, `E.is_full_dim()` | `E.is_bounded()`, `E.is_full_dim()` |
| `and(E, S)`, `plus(E, S)`, `convHull(E, S)` | `E.intersect(S)`, `E.plus(S)`, `E.convex_hull(S)` | the same |
| `contains(E, S, type, tol)`, `isIntersecting(E, S, type, tol)`, `isequal(E, S, tol)` | `E.contains(S, tol)`, `E.is_intersecting(S, tol)`, `E.isequal(S, tol)` | the same |
| `mtimes(M, E)`, `lift(E, N, dims)` | `E.linear_map(M)`, `M * E`, `E.lift(N, dims)` | `E.linear_map(M)`, `M @ E`, `E.lift(N, dims)` |
| `zonotope.origin(n)` | `Zonotope::origin(n)` | `cora.sets.Zonotope.origin(n)` |
| `radius(Z)`, `rank(Z, tol)` | `Z.ball_radius()`, `Z.rank(tol)` | `Z.ball_radius()`, `Z.rank(tol)` |
| `representsa(Z, type, tol)` | `Z.representsa(type, tol)` | `Z.representsa(type, tol)` |
| `projectHighDim(Z, N, proj)` | `Z.project_high_dim(N, dims)` | `Z.project_high_dim(N, dims)` |
| `rotate(Z, dims, angle)` | `Z.rotate(dims, angle)` | `Z.rotate(dims, angle)` |
| `quadMap(Z, Q)`, `quadMap(Z, Z2, Q)` | `Z.quad_map(Q)`, `Z.quad_map(Z2, Q)` | `Z.quad_map(Q)`, `Z.quad_map(Z2, Q)` |
| `quadMap(I, Q)` | `I.quad_map(Q)`, `I.quad_map(I2, Q)` | `I.quad_map(Q)`, `I.quad_map(I2, Q)` |
| `split(Z)`, `split(Z, N)`, `split(Z, N, maxOrder)`, `split(Z, dir)`, `split(Z, hs)` | `Z.split()`, `Z.split(N)`, `Z.split(N, max_order)`, `Z.split(dir)`, `Z.split(a, d)` | the same |
| `split(Z, dir, 'bundle')` | `Z.split_bundle(dir)` | the same |
| `[P, comb] = polytope(Z)`, `polytope(Z, 'outer:tight')` | `Z.polytope()` and `Z.facet_generators()` for `comb`, `Z.polytope("outer:tight")` | the same |
| `[Z, dHerror, gredIdx] = reduce(Z, 'adaptive', pct)` | `Z.reduce_adaptive_report(pct)` with the fields `zonotope`, `error` and `reduced` | the same |
| `[pZ1, pZ2, factor] = splitLongestGen(pZ)` | `pZ.split_longest_gen()`, `pZ.longest_gen_factor()` | the same |
| `representsa_(cPZ, 'emptySet', tol, method, iter, splits)` | `cPZ.is_empty_by_contraction(method, iterations, splits)` | the same |
| `[res, indSpec, indObj] = check(spec, S)` | `first_violation(specs, S)` with the fields `specification`, `step`, `trajectory` and `sample` | `Specification.first_violation_of(specs, S)` |
| `splitFirstGen(Z)`, `splitLongestGen(Z)` | `Z.split_first_gen()`, `Z.split_longest_gen()` | the same |
| `reduceUnderApprox(Z, method, order)` | `Z.reduce_under_approx(method, order)` | `Z.reduce_under_approx(method, order)` |
| `or(Z, S, alg, order)` | `Z.unite(S, method, order)` | `Z.unite(S, method, order)`, `Z \| S` |
| `not(E)`, `not(fs)` | `E.complement()`, `F.complement()` | `E.complement()`, `F.complement()` |
| `radius(E)`, `volume_(E)`, and the same of `fullspace` | `E.ball_radius()`, `E.volume()` (a double) | `E.ball_radius()`, `E.volume()` |
| `representsa_(E, type, tol)` | `E.representsa(type, tol)` (`Fullspace` the same) | `E.representsa(type, tol)` |
| `projectHighDim_(E, N, proj)`, `generateRandom('Dimension', n)` | `E.project_high_dim(N, proj)`, `EmptySet::generate_random(rng, n)` | `E.project_high_dim(N, proj)`, `cora.sets.EmptySet.generate_random(rng, n=None)` |
| `intervalMatrix(I)` | `I.interval_matrix()` | `I.interval_matrix()` |
| `boundaryPoint(I, dir, start)` | `I.boundary_point(dir, start)` | `I.boundary_point(dir, start)` |
| `linearSys(A, B, c, C, D, k, E, F)` | `LinearSys(A, B, c, C, D, k, E, F)`; three arguments are `LinearSys(A, B, C)` | `cora.dynamics.LinearSys(A, B, C, c=c, D=D, k=k, E=E, F=F)` |
| `nonlinearSys(f)` | `NonlinearSys(f, n)` | `cora.dynamics.NonlinearSys(f, n)` |
| `linParamSys(A, B, c, 'constParam')`, `'varParam'` | `LinParamSys(A, B, c, ParamType::constant)`, `ParamType::varying` | `cora.dynamics.LinParamSys(A, B, c, type="constant")`, `"varying"` |
| `initReach_inputDependence(sys, Rinit, params, options)`, `errorSolution(sys, options, V)` (linParamSys) | `sys.init_reach_input_dependence(R_init, U, u_const, alg)`, `sys.error_solution(V, alg)` | `sys.init_reach_input_dependence(R_init, U, u_const, time_step=h, ...)`, `sys.error_solution(V, time_step=h, ...)` |
| `getfcn(sys, params)` with `params.p` or a sampled matrix | `sys.at(p)` (`LinParamSys`: a `LinearSys`; `NonlinParamSys`: a `NonlinearSys`) | `sys.at(p)` |
| `linProbSys(A, B, C)` | `LinProbSys(A, B, C)` | `cora.dynamics.LinProbSys(A, B, C)` |
| `reach(sys, params, options)` with `options.gamma` (linProbSys), `simulateRandom`, `plot(R, dims, 'm', m)` | `sys.reach(problem, alg::ProbStandard{})` with the `gamma` of the initial `ProbZonotope`, `sys.simulate_random(problem, N)`, `plotting::plot_density(fig, R, dims, {}, m)` | `sys.reach(...)`, `sys.simulate_random(...)`, `plot_density(R, dims, m)` |
| `markovchain(field)`, `build(MC, finalStates, iInput, iState)` | `MarkovChain(field)`, `chain.build(ends, during, input, cell)` (numbers from 0) | `cora.dynamics.MarkovChain(field)`, `chain.build(...)` |
| `convertTransitionMatrix(MC, gamma)` | `chain.joint(gamma)` | `chain.joint(gamma)` |
| `simulation(options, spec)`, `simulate(sim)` (freeDriving, autonomousDriving) | `chain.simulate({.initial_probability = p, ...})`, `chain.follow(points, radius, inputs)` | `chain.simulate(...)`, `chain.follow(...)` |
| `plotP(MC, p, color)`, `plot(MC, traj, options, cell)`, `plot_reach` | `plotting::plot_probability(fig, chain, p)`, `plotting::plot_transitions(chain, input, cell, runs, R)` | `plot_probability(chain, p)` |
| `nonlinParamSys(f)`, `params.paramInt`, `params.p` | `NonlinParamSys(f, n, m, q)`, `ReachProblem::parameter_set`, `SimulationProblem::parameter` | `cora.dynamics.NonlinParamSys(f, dim=n, params=q, inputs=m)`, `parameter_set`, `parameter` |
| `options.alg = 'lin'`, `'linRem'` (nonlinParamSys) | `alg::ParamLinearization{}`, `{.linear_remainder = true}` | `alg="param_linearization"`, `linear_remainder=True` |
| `estimateParameter(sys, traj, options)` | `sys.estimate_parameter(trajectories, alg::ParameterFit{})` | `sys.estimate_parameter(trajectories, multi_step=False)` |
| `nonlinDASys(f, g, h)`, `outputSet(sys, R, R_y, params, options)` | `NonlinDASys(f, g, n, m, p, h, r)`, `sys.output_set(R, problem, alg)` | `cora.dynamics.NonlinDASys(f, g, ..., h=h, outputs=r)`, `sys.output_set(R, ...)` |
| `initReach(sys, Rinit, params, options)`, `post(sys, R, params, options)` (linParamSys) | `sys.init_reach(R_init, U, u_trans, alg)`, `sys.post(R, alg)` (`LinParamStep`) | — |
| `options.intermediateTerms`, `options.compTimePoint` | `alg::LinParamStandard::intermediate_terms`, `comp_time_point` | `intermediate_terms`, `comp_time_point` |
| `neuralNetwork` | `NeuralNetwork` | `cora.nn.NeuralNetwork` |
| `evaluate(nn, X)` | `nn.evaluate(X)` | `nn.evaluate(X)` |
| `neuralNetwork({nnLinearLayer(W, b), nnReLULayer(), ...})` | `NeuralNetwork({Linear(W, b), ReLU(), ...})`, `{W, b}` short for `Linear(W, b)` | `cora.nn.NeuralNetwork([Linear(W, b), ReLU(), ...])`, `(W, b)` short for `Linear(W, b)` |
| `nnLinearLayer`, `nnIdentityLayer`, `nnConv2DLayer`, `nnConvTranspose2DLayer`, `nnElementwiseAffineLayer`, `nnBatchNormLayer`, `nnAvgPool2DLayer`, `nnLipConstrLinearLayer`, `nnReshapeLayer` | `Linear`, `Identity`, `Conv2d` (with `Conv2dOptions`), `ConvTranspose2d`, `ElementwiseAffine`, `BatchNorm`, `AvgPool2d`, `LipConstrLinear`, `Gather` | the same names in `cora.nn` (`Conv2d(..., stride=, dilation=, pads=, groups=)`) |
| `nnReLULayer`, `nnSigmoidLayer`, `nnTanhLayer`, `nnSquareLayer`, `nnExpLayer`, `nnRootLayer`, `nnInvSqrtRootLayer`, `nnSoftPlusLayer`, `nnSoftmaxLayer`, `nnGroupSortLayer`, `nnMaxPool2DLayer` | `ReLU()`, `Sigmoid()`, `Tanh()`, `Square()`, `Exp()`, `Root()`, `InvSqrtRoot()`, `Softplus(k)`, `Softmax()`, `GroupSort(g)`, `MaxPool2d(pool, input)`; the size from the layer before, `ReLU(n)` at the start | the same names in `cora.nn` |
| `nnCompositeLayer(layers, 'add')`, `'concat'` | `Composite(paths, Aggregation::add)`, `Aggregation::concat` | `cora.nn.Composite(paths, "add")`, `"concat"` |
| `neurNetContrSys(sysOL, nn, dt)` | `NeurNetContrSys(plant, nn, dt)` | `cora.dynamics.NeurNetContrSys(plant, nn, dt)` |
| `reach(sys, params, options)` (neurNetContrSys), `options.nn.add_approx_error_to_GI` | `sys.reach(X0, U, t_final, {.plant = alg::Linearization{...}, .nn = NnOptions{...}}, spec)` | `sys.reach(X0, t_final, time_step=..., input_set=..., add_approx_error_to_gi=...)` |
| `reach(sys, params, options)` | `sys.reach(problem, alg)` | `sys.reach(X0, t_final=..., alg=..., ...)` |
| `simulate(sys, params)` | `sys.simulate(problem, alg)` | `sys.simulate(x0, t_final=...)`, with `time_step=...` to sample |
| `simulateRandom(sys, params, options)` | `sys.simulate_random(problem, alg, num_samples, rng)` (`rng` optional: a fresh `Rng(kSeed)`), with the `ReachProblem` of `reach` | `sys.simulate_random(problem, num_samples=..., rng=...)`, or `sys.simulate_random(X0, num_samples=..., t_final=..., ...)` |
| `verify(sys, params, options, spec)` | `sys.verify(problem, specs, alg)` | `sys.verify(R0, specs=..., alg=..., ...)` |
| `outputSet(sys, R)` | `sys.output_set(R)` | `sys.output_set(R)` |
| `computeGO(sys, ...)` (the general output model, `p_GO`) | `sys.general_output_model(steps, x0, u)`, a `GeneralOutputModel` | `sys.general_output_model(steps, x0, u)`, a `cora.dynamics.GeneralOutputModel` with the fields `A`, `B`, `C`, `D`, `x`, `y`, `E`, `F` |
| `taylorMatrices` (F) | `sys.correction_matrix_state(dt, eta)` | `sys.correction_matrix_state` |
| `taylorMatrices` (G) | `sys.correction_matrix_input(dt, eta)` | `sys.correction_matrix_input` |
| `particularSolution_*` of reach's input (through `B`) | `sys.input_solution(U, dt, eta)` | — |
| `canonicalForm(sys, U, uVec, W, V, vVec)` | `sys.canonical_form(U, u_vec)` | `sys.canonical_form(U, u_vec=None)` |
| `isCanonicalForm(sys)` | `sys.is_canonical_form()` | `sys.is_canonical_form()` |
| `homogeneousSolution`, `affineSolution` | `sys.homogeneous_solution(X, dt, eta)`, `sys.affine_solution(X, u, dt, eta)` | the same |
| `particularSolution_timeVarying`, `particularSolution_constant` | `sys.particular_solution_time_varying(U, dt, eta)`, `sys.particular_solution_constant(U, dt, eta)` | the same |
| `oneStep`, `errorSolution_adaptive`, `trajectoryError` | `sys.one_step(X, U, u, dt, eta)`, `sys.error_solution_adaptive(...)`, `sys.trajectory_error(...)` | the same |
| `initReach`, `post` (with `options` as state) | `sys.init_reach(R_init, U, u_trans, alg)`, `sys.post(state, alg)` | `sys.init_reach(R_init, U, u_trans, alg=..., ...)`, `sys.post(state, alg=..., ...)` |
| `isequal(sys, sys2, tol)`, `eq`, `ne` | `sys.isequal(sys2, tol)`, `==`, `!=` | `sys.isequal(sys2, tol=None)`, `==`, `!=` |
| `display(sys)` | `sys.display()`, `std::cout << sys` | `repr(sys)` |
| `generateRandom('StateDimension', n, ...)` | `LinearSys::generate_random(rng, n, m, p, ...)` | `cora.dynamics.LinearSys.generate_random(rng, ...)` |
| `nonlinearSys(linsys)` | `sys.nonlinear_sys()` | `sys.nonlinear_sys()` |
| `priv_expmRemainder` | `sys.expm_remainder(dt, eta)` | `sys.expm_remainder` |
| `params.R0` | `ReachProblem::initial_set` | keyword `initial_set` (or the first argument) |
| `params.U` | `ReachProblem::input_set` | keyword `input_set` |
| `params.x0` | `SimulationProblem::initial_state` | keyword `initial_state` (or the first argument) |
| `params.u` | `SimulationProblem::input` (`input_signal`: one input per step, discrete time) | keyword `input` |
| `params.W`, `params.V`, `params.uTransVec` | `ReachProblem::disturbance_set`, `noise_set`, `input` | the same keywords |
| `params.tFinal` | `t_final` | `t_final` |
| `options.timeStep` | `alg::Standard::time_step`, ... | `time_step` |
| `options.taylorTerms` | `taylor_terms` | `taylor_terms` |
| `options.zonotopeOrder` | `zonotope_order` | `zonotope_order` |
| `options.linAlg = 'standard'` | `alg::Standard{...}` | `alg="standard"` |
| CORA.cpp only: the steps of `standard` | `alg::Standard`: the proven steps wherever they can read the problem, else, with a warning, CORA's recurrence repaired; `HybridReachSet::proven` | `alg.Standard`, `HybridReachSet.proven` |
| CORA.cpp only: the curvature of the sound steps | `alg::Standard::curvature`: `Curvature::automatic` (`speed` with a constant input, else `matrix`), `matrix` (from `x`), `speed` (from `A x + u`, tighter at a rest point) | `curvature="auto"`, `"matrix"`, `"speed"` |
| `options.linAlg = 'wrapping-free'` | `alg::WrappingFree{...}` | `alg="wrapping_free"` |
| `options.linAlg = 'fromStart'` | `alg::FromStart{...}` | `alg="from_start"` |
| `options.linAlg = 'decomp'`, `options.partition` | `alg::Decomposition{...}`, `partition` (0-based blocks) | `alg="decomposition"`, `partition=[[0, 1], [2, 2]]` |
| `options.linAlg = 'adaptive'` (linearSys), `options.error` | `alg::Adaptive{.error = ...}` | `alg="adaptive"`, `error` |
| `options.verifyAlg = 'reachavoid:supportFunc'` | `alg::ReachAvoidSupportFunction{}`: `steps`, `shrink` (CORA's 100 and 0.2 are fixed) | `alg="reach_avoid_support_function"`, the same names |
| `options.verifyAlg = 'reachavoid:zonotope'` | `alg::ReachAvoidZonotope{}` | `alg="reach_avoid_zonotope"` |
| `options.verifyAlg = 'reachavoid:krylovSuppFunc'` (the ARCH26 competition's copy of CORA; its scripts call `reachSuppFuncsKrylov`) | `alg::ReachAvoidKrylov{...}`: `time_step` (`options.timeStep`, 0: `t_final / 1000`), `min_time_step`, `taylor_terms`, `krylov_error` (`krylovError`), `krylov_step` (`krylovStep`) | `alg="reach_avoid_krylov"`, the same names |
| `options.alg = 'lin'` (nonlinearSys) | `alg::Linearization{...}` | `alg="linearization"` |
| `options.tensorOrder`, `options.errorOrder`, `options.intermediateOrder` | `alg::Linearization::tensor_order`, `error_order`, `intermediate_order` (in a hybrid automaton: `alg::HybridStandard::flow`) | `tensor_order`, `error_order`, `intermediate_order` |
| `options.alg = 'lin-adaptive'` (nonlinearSys), `options.redFactor` | `alg::LinearizationAdaptive{...}`: `zeta_z` (`redFactor`), `decr_factor`, `zeta_phi`, `zeta_k`, `taylor_terms`, `zonotope_order` | `alg="linearization_adaptive"`, the same names |
| `options.alg = 'poly-adaptive'` (nonlinearSys), `options.polyZono.maxDepGenOrder`, `maxPolyZonoRatio` | `alg::PolynomializationAdaptive{...}`: `zeta_z` (`redFactor`), `decr_factor`, `zeta_phi`, `d_h_used` (`dHused`), `taylor_terms`, `max_dep_gen_order`, `max_poly_zono_ratio`; C++ only (`NonlinearSys::reach` with a `ReachProblem<PolyZonotope>`) | none |
| `R.timeInterval.time`, `R.timePoint.time` (adaptive step sizes) | `R.time`: the step times t_0, ..., t_K | `R.time` |
| `nonlinearSys(fun)` with `fun(x, u)`; `[A, B] = jacobian(x, u)` | `NonlinearSys(f, n, m)`, `Jacobians{A, B}` | `NonlinearSys(f, dim, inputs=m)` |
| `reachSet` | `ReachSet<S>` (`ReachSet<>` for zonotopes) | `cora.dynamics.ReachSet` |
| `R.timeInterval.set` | `R.time_interval` | `R.time_interval` |
| `R.timePoint.set` | `R.time_point` | `R.time_point` |
| `[res, fals, savedata]` of verify | `VerifyResult{verified, falsification, decided_by, ...}` | `cora.dynamics.VerifyResult` |
| `savedata.tComp` | `computation_time` | `computation_time` |
| `nrSteps` | `num_steps` | `num_steps` |
| `specification(S, 'safeSet')` | `Specification::safe_set(S)` | `cora.specification.Specification.safe_set(S)` |
| `specification(S, 'unsafeSet')` | `Specification::unsafe_set(S)` | `cora.specification.Specification.unsafe_set(S)` |
| `check(spec, S)` | `spec.check(S)` | `spec.check(S)` |
| `specification(@(S) ..., 'custom')` | `Specification::custom(predicate)` | `cora.specification.Specification.custom(predicate)` |
| `kleene.True`, `kleene.Unknown`, `kleene.False`; `fourValued.Inconclusive` | `Kleene::true_`, `Kleene::unknown`, `Kleene::false_`; `FourValued::inconclusive` | `cora.specification.Kleene.true_`, ...; `FourValued.inconclusive` |
| `kleene.fromBool(b)`, `fourValued.fromKleene(k)` | `kleene::from_bool(b)`, `from_kleene(k)` | `Kleene.from_bool(b)`, `FourValued.from_kleene(k)` |
| `pointSegmentSignal(timePoints, values)` | `PointSegmentSignal<bool>(time_points, values)` | `cora.specification.PointSegmentSignal(time_points, values)` |
| `kleeneSignal(signal, isUnknown)`, `fourValuedSignal(...)` | `KleeneSignal(time_points, values)`, `FourValuedSignal(...)` (`PointSegmentSignal<Kleene>`, `<FourValued>`; one value per point and interval) | `KleeneSignal`, `FourValuedSignal` |
| `[t, incl] = findLast(sig, match)` | `sig.find_last(match)`: `StlEndpoint{value, closed}` | `sig.find_last(match)`: `(t, closed)` |
| `finiteSignal(time, value)` (Boolean, Kleene) | `FiniteSignal<bool>`, `FiniteSignal<Kleene>` (alias `FiniteKleeneSignal`) | `FiniteSignal`, `FiniteKleeneSignal` |
| `tentativeKleeneSignal`, `finiteKleeneSignalBuilder` | `TentativeKleeneSignal`, `FiniteKleeneSignalBuilder` | the same names |
| `atomicProposition(set, dims, locs)`, `canBeTrue(ap, S, loc)` | `AtomicProposition(S, dims, locs)` (0-based), `ap.can_be_true(S, loc)` | `AtomicProposition(S, dims=..., locs=...)`, `ap.can_be_true(S, loc)` |
| `linearReset(A, B, c)`, `evaluate(reset, X, U)` | `LinearReset(A, B, c)`, `reset.evaluate(X, U)` | `cora.dynamics.LinearReset(A, B, c)`, `reset.evaluate(X, U)` |
| `transition(guard, reset, target)` | `Transition(guard, reset, target)` (0-based target) | `cora.dynamics.Transition(guard, reset, target)` |
| `levelSet(eq, vars, compOp)`, `levelSet.empty(n)`, `levelSet.Inf(n)` | `LevelSet(eq, n, ops)` (`eq` an `Expr` of the states), `LevelSet::empty(n)`, `LevelSet::inf(n)` | - |
| `contains_(ls, S)`, `isIntersecting_(ls, S)`, `tightenDomain(ls, I, type)`, `not(ls)`, `splitEquality(ls)` | `ls.contains(S, tol)`, `ls.is_intersecting(S, tol)`, `ls.tighten_domain(I, type)`, `ls.complement()`, `ls.split_equality()` | - |
| `taylm(I)`, `taylm(Z)`, `interval(tay)`, `interval(tay, 'bnb')` | `Taylm::from_interval(I)`, `Taylm::from_zonotope(Z)`, `t.bounds()`, `t.interval()`, `t.interval("bnb", eps)` (the methods `optBnb`, `optBnbAdv`, `optLinQuad`, `optBernstein` are the `method` of `interval`) | `cora.sets.Taylm.from_interval(I)`, `t.bounds()`, `t.interval(method="bnb", eps=...)` |
| `getCoef(tay)`, `getRem(tay)`, `getSyms(tay)` | `t.get_coef()` (the coefficient of every monomial), `t.remainder()`, `t.get_syms()` (an `Expr` of the variables) | `t.get_coef()` (a dict), `t.remainder` (a pair), `t.get_syms()` |
| `sum(T)`, `prod(T)`, `det(T)`, `trace(T)` of an array of `taylm` | `Taylm::sum(list)`, `Taylm::prod(list)`, `Taylm::det(rows)`, `Taylm::trace(rows)` | the same, with lists |
| `affine(lb, ub)` | `Taylm::affine(I)` (the models of order 1) | `cora.sets.Taylm.affine(I)` |
| `zoo(I, methods, names, max_order, eps, tol)`, `interval(z)` | `Zoo::from_interval(I, methods, max_order, eps)` (one scalar `Zoo` per coordinate; the variables are positions), `z.interval()`, `Zoo::evaluate(f, x)` | `cora.sets.Zoo.from_interval(I, methods, max_order, eps)`, `z.interval()` |
| `funHan(x)`, `ls.der.grad` | `ls.fun_han(x)`, `ls.gradient(i, j)` | - |
| `location(name, inv, trans, sys)` (sys with c) | `Location(name, inv, trans, flow, c)` | `cora.dynamics.Location(name, inv, trans, flow, c)` |
| `hybridAutomaton(name, loc)`, `reach(HA, params, options, spec)` | `HybridAutomaton(name, locs)`, `HA.reach(problem, alg, specs)` | `cora.dynamics.HybridAutomaton`, `HA.reach(X0, t_final=..., ...)` |
| `params.startLoc`, `params.finalLoc`, `params.tStart` | `HybridReachProblem::start_location`, `final_locations`, `t_start` | the same keywords |
| `options.guardIntersect`, `options.enclose`, `options.guardOrder` | `alg::ZonoGirard`, `alg::NondetGuard`, `alg::ConZonotopeGuard{enclose, guard_order}`, `alg::PolytopeGuard`, `alg::HyperplaneMap`, `alg::Pancake` | `guard_intersect="zono_girard"`, `enclose=["box"]`, `guard_order`, `guard_options={"steps": 100}` |
| `options.intersectInvariant` | `alg::HybridStandard{.intersect_invariant = true}` | `intersect_invariant=True` |
| `CORAerror('CORA:wrongValue', ...)` | `cora::Error`, id `Error::wrong_value` | `cora.errors.WrongValue` (a `ValueError`) |
| `CORAwarning('CORA:...', ...)` | `cora::warn(Warning::approximation, message)` (kinds of `warnings.def`) | `cora.CORAWarning`, one subclass per kind (`cora.errors.ApproximationWarning`) |
| `CHECKS_ENABLED` | `ChecksScope`, `set_checks_enabled`, CMake `CORACPP_CHECKS` | `with cora.checks(False):` |
| CORA.cpp only: the exact check of linear programs | `LinProgCheckScope`, `set_default_linprog_check` (`"auto"`, `"on"`, `"off"`), env `CORACPP_LINPROG_CHECK` | `with cora.linprog_check("on"):`, `cora.set_default_linprog_check` |
| `withinTol(a, b, tol)` | `within_tol(a, b, tol)` | — |
| default `tol` of each function (eps, 100*eps, 1e-8, ...) | `ToleranceScope`, `set_default_tolerance`, `default_tol(dtype)` | `with cora.tolerance(1e-10):`, `cora.set_default_tolerance`, `cora.default_tol(dtype)` |
| `CORAcolor(identifier)` | `cora_color(identifier)` | `cora.plotting.cora_color` |
| `useCORAcolors(scheme)` | `use_cora_colors(scheme)` | `cora.plotting.use_cora_colors` |
| `plot(S, dims, ...)` | `plot(fig, S, dims, options)`, `plot(fig, S, options)` (dims 0, 1) | `cora.plotting.plot(S, dims, ...)`, `S.plot(dims, ...)` |
| `plotOverTime(R, dim, ...)` | `plot_over_time(fig, R, dim, options)` | `cora.plotting.plot_over_time(R, dim, ...)` |
| `plotRandPoint(S, dims, N)` | `plot_rand_point(fig, S, dims, N, rng, options)` (`rng` optional: a fresh `Rng(kSeed)`) | `cora.plotting.plot_rand_point(S, dims, N, rng)` |
| CORA.cpp only: a zoomed inset of a region | `fig.zoom({.x, .y, .at, .size, .box, .tick_labels})` | `fig.zoom(x, y, at, size, box, tick_labels)`, `cora.plotting.zoom(x, y, ...)` |
| `FaceColor`, `EdgeColor`, `FaceAlpha`, `LineWidth`, `Unify`, `Set` | `face_color`, `edge_color`, `face_alpha`, `line_width`, `unify`, `set` | the same keywords |
| `fig2tikz`, matlab2tikz | `fig.tikz(options)`, `fig.save_tikz(path, options)` | `fig.save_tikz(path, ...)`, `cora.plotting.save_tikz(path)`, `cora.plotting.subplots` |

## Names that differ from the rule, and why

- **Changed beyond snake_case:**
  - `and` and `or` are keywords of C++ (alternative tokens), so they are `intersect` and
    `unite`. The operators `&` and `|` stay.
  - `mtimes` is MATLAB's name of an operator, so it is `linear_map` for a set under a matrix and
    `matmul` for the product of matrices (an interval matrix, a matrix zonotope); `projectOnHyperplane` takes the
    constraint of the hyperplane (a normal and an offset), as CORA.cpp has no hyperplane class.
  - `not` is a keyword of C++ (an alternative token), so the complement of `emptySet` and
    `fullspace` is `complement`.
  - `interval.Inf` is `unbounded`, because `inf` is the lower bound.
  - `stl`'s `nonlinearOperator(e, op)` (the function `op`, such as `sin`, of an expression) is
    `StlExpr::apply(op)`: what it does, not how CORA classifies it; C++ has no overloaded `sin` on
    expressions of formulas beside `std::sin`.
  - `linComb` is `linear_combination` and `convHull` is `convex_hull`: words, not
    abbreviations. So are `constrSat` (`constraints_satisfied`), `cubMap` (`cubic_map`) and `dH2box`
    (`hausdorff_distance_to_box`).
  - `probZonotope`'s `sup` and `max` are `sup_norm` and `max_density`: `sup` is the upper bound of
    an interval and `max` the maximum of tensors elsewhere, while these are the largest absolute
    coordinate of the confidence set and the density on its m-sigma bound.
  - `infNorm` is `infinity_norm` and `expmInd` is `expm_independent` (`Ind` is *independent*; `Inf` is
    also the unbounded interval), as words, not abbreviations. `expm` is a term of art.
  - `le` and `lt` (operators of MATLAB) are `less_equal` and `less`, as Tensor names them;
    `mrdivide` (the division by a number) is `divide` and `mpower` is `matrix_power`: words, not
    abbreviations. The one exception is `minkDiff`, which is `mink_diff` (CORA's name, in snake
    case) on every class, as it is the name users know.
  - `timeInt` is `time_interval`, `tComp` is `computation_time`, `nrSteps` is `num_steps` and
    `fals` is `falsification`, for the same reason.
  - `Reach` is `ReachSet`, as CORA's `reachSet`: one template `ReachSet<S>` for every system and
    set class, and `Trajectory` for every `simulate` (see CONTRIBUTING.md, Design principles).
    Python names a template instance by its set type: `ReachSet` is the `Zonotope` default,
    `ReachSetPolyZonotope` is `ReachSet<PolyZonotope>` and `ReachSetSet` is `ReachSet<Set>`
    (a hybrid branch). `ReachProblem` is `ReachProblem<Zonotope>`. A new instance follows the
    scheme: the class name followed by the set type.
  - `R0`/`x0`/`U`/`u` are `initial_set`/`initial_state`/`input_set`/`input` as keywords. They stay
    as local variable names in the code, as the formulas write them.
- **Kept against the rule:**
  - CORA's error identifiers (`"CORA:wrongValue"`) and color identifiers (`"CORA:reachSet"`) are
    strings of CORA's protocol.
  - The oracle's JSON keys (`timeStep`, `tFinal`) and the benchmark data keys are files and
    protocols shared with CORALean and MATLAB.
  - `cora.matlab` keeps CORA's names: `intervalMatrix`, `linearSys`, `reach(X0, timeStep, ...)`,
    `outputSet`, `timeInt`, `timePoint`. MATLAB CORA's `toPy`/`fromPy` call them.
  - `examples/matlab/*.m` is MATLAB code and follows CORA's style.
  - Constants are `kName` (Google style), and the single-letter mathematical names (`A`, `B`, `C`,
    `G`, `M`) stay capital, as in the papers.
  - Names of other libraries (Eigen's `cwiseAbs`, unittest's `setUp`) are theirs.
