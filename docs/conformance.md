# Conformance and identification

Reachset conformance asks whether the reachable sets of a model hold every behaviour measured on
the real system (checking, CORA's `isconform`), and which uncertain sets make them do so at least
cost (synthesis, CORA's `conform`). Identification fits the model itself (CORA's `identify`).
CORA.cpp ports the mathematics and the guarantees of CORA's implementation [1, 2] and builds them
on `Tensor`, so that the data, the models and the costs live on any backend and device and, on
torch, pass gradients. Part of #213.

This page covers trajectories and test suites, the discrete-time linear system, conformance of
linear, nonlinear and ARX models with the options of `conform`, linear and nonlinear
identification, the ARX models, and the identification of hybrid automata.

## Data: `Trajectory`

```
Trajectory(u, x, y, t, time_step, name)       CORA's trajectory; a test suite is one object
  u (M, K_u, m)      nominal inputs, K_u = K or K - 1
  x (M, S, K_x, n)   states; K_x = K, or 1 for the initial state only
  y (M, S, K, p)     measured outputs; S realizations from one initial state under one input
```

CORA keeps a test suite as an array of `trajectory` objects; here the M test cases are the leading
axis of one batch, so every operation runs on all of them at once. Lower ranks are read as one test
case (`x (K, n)`). Test cases of different lengths are joined by `Trajectory.concat`, which pads
with NaN; NaN entries count as not measured everywhere (CORA pads the same way, inside its
algorithms). `uniform_time_step` (CORA's `uniformTimeStepSize`) and `data_points`
(`getDataPoints`) are matrices of weights on the time axis, so they run on the device and are
differentiable.

## The system: `LinearSysDT`

`x(k+1) = A x + B u + c + E w`, `y = C x + D u + k + F v`, as CORA's `linearSysDT`; absent matrices
stay absent (no input, zero offset, `C = I`). `simulate` runs all initial states of `x0 (M, n)` at
once and returns a `Trajectory`; `reach` is CORA's `linAlg = 'standard'`; `general_output_model` gives the
matrices `C_k = C A^k` and `D_kj` that map the initial state and the inputs to the outputs (CORA's
`computeGO`), batched as tensors `(K, p, n)` and `(K, K, p, m)`. `LinearSys.linear_sys_dt(dt)` samples
a continuous system by one exponential of `[A B; 0 0]`.

## Conformance

The uncertain quantities are deviations from a nominal run (CORA's convention): `x(0)` in
`x0 + R0`, `u(k)` in `u_nom(k) + U`, `w` in `W`, `v` in `V`. The disturbance and the noise become
inputs (`B' = [B E 0]`, `D' = [D 0 F]`, `U' = U x W x V`, CORA's `augment_u_with_w/v`), and the
output at time point k is

```
y(k) = y_nom(k) + C_k (x(0) - x0) + sum_{j <= k} D_kj (u'(j) - u'_nom(j))
```

so the reachable output set of a test case is a zonotope whose generators are `C_k G_R0` and
`D_kj G_U'`, centered at the nominal output of the centers.

- **Checking** (`isconform`, CORA's type `"dyn"`): every deviation `y(k) - y_nom(k)` lies in its set
  (exact zonotope containment, up to `tol`). With `t_final = inf` Corollary 1 of [3] decides every
  horizon from the first step of the measured states.
- **Synthesis** (`conform`, CORA's type `"white"` [1]): the generators are scaled by `alpha` in
  `[a_min, a_max]` and the centers moved by `dc` (at most `cp_lim`), at the least interval norm
  `sum_k w_k sum |G_k| alpha` — one linear program. Two encodings of the containment, as CORA's
  `priv_conform_whiteCon`: `"gen"` writes each deviation as `G_k beta` with `|beta| <= alpha` (one
  block of variables per measurement), `"half"` bounds the support along the facet normals of
  `G_k` [4] (one row per facet and step, independent of the number of measurements). Both give the
  same optimum for full-dimensional output sets. The default `"auto"` takes `"half"` when every
  output set is full-dimensional and `"gen"` otherwise.

### Gradients: the gray box

The linear program is solved on the host; its value is returned as a tensor that carries the
gradient of the **optimal** cost with respect to everything the program is built from: the system
matrices, the shapes of the sets and the measurements. By the envelope theorem that gradient is the
one of the Lagrangian `f'x + lambda'(A_ineq x - b_ineq) + mu'(A_eq x - b_eq)` at the optimum with
its multipliers held fixed (the multipliers come from the simplex method; the bounds of the
variables are constants and drop out). The returned cost is `L - L.detach() + fval`: exactly the
optimal value, with the Lagrangian's gradient. Where the optimal basis changes the cost is not
differentiable; the gradient is then the one of the basis found.

This replaces CORA's gray-box synthesis (`priv_conform_gray`: `fmincon` or a genetic algorithm over
the model parameters, each evaluation one linear program) by gradient descent through `conform`:
`examples/python/example_linear_sys_dt_conform_02_gray_box.py` fits the parameters of the pedestrian
model with Adam. The gradient is checked against central differences of the solved programs in
`tests/dynamics/linear_sys_dt/test_linear_sys_dt_conform_torch.cpp` and
`tests/python/test_linear_sys_dt.py`.

### The options of `conform`

`alg::ConformWhite` (Python: keywords of `conform`) holds CORA's `options.cs`:

- **`cost = "frob"`**: the sum over the time points of the squared Frobenius norms of the scaled
  generators, `sum_k w_k sum_l |P^(1/2) G_k e_l|^2 alpha_l^2 / 2` (CORA's `quadprog` objective,
  `P` the weighting of the outputs). A convex quadratic program, solved exactly by the primal
  active-set method [8, Alg. 16.3] from a vertex of the cost linearized at `alpha = 1` (steps on a
  working set of independent rows, the nearest blocking row entering, the most negative multiplier
  leaving), so the cost is the optimum to rounding and the multipliers give the gradient as for
  the interval norm. On `"gen"` it takes the facets when the sets allow (the
  same optimum, few variables).
- **`num_rotations`**: the interval norm also along random rotations `R` of the outputs,
  `sum |R G_k| alpha` (CORA's `numRotations`); the rotations are orthonormal bases by Gram-Schmidt
  from normal vectors of the seed `seed`, so a run repeats.
- **Outliers** (`num_outliers`, `outlier_method`): that many test cases may lie outside the sets.
  `"rmse"` leaves out those of the largest root-mean-square deviation from the nominal outputs;
  `"greedy"` (CORA's `searchG`) removes one test case at a time, the one whose removal lowers the
  cost most; `"search"` (CORA's `search`) follows every removal [9, Sec. 5.1.1]. Only test cases on
  the boundary of the sets are tried (the tight facets; for `"gen"` every test case). The result
  is the best program found, its outliers in `ConformResult.outliers`. `"MILP"` chooses them by
  one mixed-integer program (`milinprog`), a binary per test case on the right-hand sides of its
  measurements, and then solves the program without them; it needs `constraints = "gen"` and
  `cost = "interval"`.
- **Recursion** (`recursive`, `batch_size`, `forgetting`, `forgetting_cost`, `num_points`,
  `num_clusters`): the test cases in batches, one program after the other, without center moves
  [10]. `"alpha"` bounds the factors below by those of the batch before times `forgetting`, the
  cost of the earlier batches scaled by `forgetting_cost`; `"unsico"` keeps the facets of the
  earlier batches, each normalized, clusters of similar rows (k-means [11]) replaced by their
  envelope unless that cuts off one of `num_points` optimal points. Needs the interval norm;
  `"unsico"` the facets.
- **Classification** (`task = "class"`): the outputs are one-hot labels (an entry above 0.5 marks
  the class); every set must reach the half-space where the true class leads every other by the
  robustness. `"gen"` writes a point of the set per true class, `"half"` a point bounded by the
  facets; both are the programs of [9].

The gradient (the envelope theorem above) holds for the regression task without recursion; with
outliers it is the gradient of the program left at the end.

### Nonlinear systems and the ARX models

`NonlinearSysDT.conform` linearizes the system along the nominal run of every test case
(`general_output_model`, CORA's `computeGO` of `nonlinearSysDT`: the Jacobians along the run, the disturbance
`w` added to the state and the noise `v` to the output). The output sets are those of the
linearization, one set of general output matrices per test case, and the program is that of the linear systems
with the centers fixed (CORA moves no centers for nonlinear systems). The cost sums over the test
cases, as CORA's.

`LinearARX.conform` and `isconform` take the window of the first `p` outputs as the initial state
(`initial_set` is a set of windows) and the noise as an input of the current output (`B_0 = I`, as
`reach`); CORA's ARX test suites start from that window too. `NonlinearARX.conform` linearizes
along the nominal run (`general_output_model` with the maps `E` of the linearization), the noise entering
through `E`.

## Identification

`LinearSysDT.identify(T, alg)` and `LinearSys.identify(T, alg)` fit `[A c B]` to the states of
trajectories:

- `"dmd"` (`alg::Dmd`, CORA's `priv_identifyDMD` [5]): the candidate of every rank of the singular
  value decomposition of the regressors `[x; 1; u]`, all ranks at once as a running sum of rank-one
  terms; the candidate whose simulation fits best (CORA's `computeError`), all candidates simulated
  in one batch. A continuous system fits the derivatives (central differences), and its candidates
  are simulated exactly, each discretized by one exponential.
- `"opt"` (`alg::SimulationFit`, CORA's `priv_identifyOpt`): the least squared error of the
  simulated states, by Levenberg-Marquardt with the exact Jacobian (forward sensitivities; for a
  continuous system the derivative of the exponential by Van Loan's block formula), started at the
  `"dmd"` fit.

Both return the system with `B` (if the data has inputs) and `c`.

## Nonlinear identification

`NonlinearSysDT.identify(T, alg, basis, time_step)` and `NonlinearSys.identify(T, alg, basis)` fit
models linear in their coefficients, `x+ = Theta phi(x, u)` and `x' = Theta phi(x, u)`, with the
template functions `phi` written as expressions (`cora/global/expr.h`), so a fit is a
`NonlinearSysDT` or `NonlinearSys` like any other, with exact derivatives for `reach`.

- **Templates** (`IdentifyBasis`, CORA's `basis`, `phi`, `inpAff`): `"trig"` (the default) the states,
  their cosines and sines and all products of two of them, `"quad"` the states and their products,
  `"cubic"` and `"all"` also the products of three; then a constant and the inputs. `input_affine`
  keeps the inputs linear; `false` lets them multiply. `phi` replaces the kind with any list of
  expressions (Python: a function `phi(x, u)`).
- **Algorithms**: `"dmd"` (`alg::Dmd`) the candidates of every rank of the dynamic mode
  decomposition of `phi` [5], ranked by the simulation error; `"opt"` (`alg::SimulationFit`)
  Levenberg-Marquardt through the simulation with the exact Jacobian (forward sensitivities; in
  continuous time through the four stages of the classical Runge-Kutta step, CORA's integrator of
  `"opt"`); `"sparse"` (`alg::Sparse`) the support by the sequentially thresholded least squares of
  SINDy [6], then CORA's refinement (the decomposition on the support, every rank); `"nested"`
  (`alg::Nested`) per state the best of CORA's 36 templates `op(g1(a1'v), g2(a2'v))`, each fit by
  Levenberg-Marquardt with the derivatives of its expression.

All candidates and all trajectories run in one batch `(R, M, n)`; a run that diverges is never
chosen. A continuous system takes its derivatives from the data as measured (central differences,
CORA's `getDataPoints`) and its candidates are ranked by Runge-Kutta steps on the data resampled at
the mean step, where CORA integrates each with `ode45`.

## ARX models

`LinearARX(A_bar, B_bar, dt)` is CORA's `linearARX`, `y(k) = sum_i A_i y(k-i) + sum_i B_i u(k-i)`,
with the lags as the leading axis of `A_bar (p, q, q)` and `B_bar (p + 1, q, m)`.
`NonlinearARX(f, q, m, p, dt)` is CORA's `nonlinearARX`, `y(k) = f(window, inputs)`, the window of
the `p` past outputs and the `p + 1` latest inputs oldest first (CORA's code; its header says newest
first). The first `p` outputs of a run are given.

- `simulate` runs all `M` runs at once; `general_output_model` gives `C (K, q, p q)` and `D (K, K, q, m)`
  (the nonlinear model linearized along its nominal run, with the maps `E` and `F` of the
  linearization errors), by the recursion of the model on its coefficients.
- `LinearARX.reach` is exact: one batched product from the general output model, every input set independent
  [7] (CORA's three algorithms give the same sets); the initial window may be any zonotope, the
  noise set enters as an input. `NonlinearARX.reach` runs the state-space form `[window;
  u(k-p..k-1)]` with the input `u(k)`, each step `NonlinearSysDT.post`, so successive windows keep
  the inputs they share.
- `NonlinearARX.nonlinear_sys_dt()` is CORA's conversion (the state is the window, the input the
  `p + 1` latest inputs). `LinearSysDT.linear_arx(method)` gives the model of the input
  `[u; w; v]`: `"observer"` the deadbeat-observer model of the least order (the observability index)
  from one pseudo-inverse of the observability matrix, `"cayley_hamilton"` from the characteristic
  polynomial.
- `LinearARX.identify(T, alg, p)` fits the outputs of trajectories (`"dmd"`, `"opt"`);
  `NonlinearARX.identify(T, alg, p, basis)` uses the templates and algorithms of the nonlinear
  systems on the window and the inputs, where CORA uses genetic programming.

On torch every operation of the ARX models is differentiable: the size of the reachable sets, a
simulation error or the ARX model of a state-space system pass gradients to the matrices
(`tests/dynamics/linear_arx/test_linear_arx_torch.cpp`).

## Hybrid automata

`HybridAutomaton.simulate` runs the automaton (CORA's `simulate`): a linear flow exactly by the
exponential of `[A B c; 0 0 0]` over each step, a nonlinear one by classical Runge-Kutta steps; the
time a run leaves its invariant is found by bisection of the step (60 halvings), and the first
guard that holds the state there fires its reset. A run that leaves its invariant where no guard
holds it stops (NaN after, location `-1`). All runs share one grid of the time step. Python and
C++ return the same `Trajectory`, with `locations`.
`best_initial_location` is CORA's `bestInitialMode`: of the locations whose invariant holds the
first state, the one whose flow follows the run best.

`HybridAutomaton.identify(T, alg::HybridIdentify)` fits an automaton of linear locations to state
trajectories. CORA clusters the data points and grows a decision tree on them, whose leaves become
the invariants and guards. CORA.cpp keeps the clustering and replaces the tree by the observed
switches, with well-known algorithms:

1. **Data**: the runs on a uniform grid, the jumps (steps far longer than the steps around them),
   the derivatives by central differences between jumps (CORA's Equation (3); second order at the
   ends of a stretch).
2. **Local models** (Ferrari-Trecate et al. [12], CORA's windows): an affine model
   `dx = [A c B] [x; 1; u]` by least squares on windows of `2 (n + 1 + m) + 1` points; every point
   takes the window of least residual that holds it.
3. **Clusters**: k-means++ [11] with Lloyd's iteration [13] on the standardized models, then
   k-plane clustering [14]: the model of every cluster refit to its points, every point reassigned
   to the model that fits its derivative best, a location left only after a dwell of `n + 1 + m`
   points, until the labels settle. `C` clusters start from k-means and from the clusters of
   `C - 1` with the points they fit worst split off; the better one is kept. More clusters are tried
   while the error of the runs simulated with them improves by more than `threshold` (CORA's
   Equation (8)).
4. **Automaton**: one location per cluster. Every observed crossing `(from, to, jump)` gets an exit
   surface: the plane through its crossing points (midpoints of a switch, the points before a jump)
   by total least squares, or with fewer than `n` points the plane through their mean normal to the
   line between the clusters, oriented so that most points of `from` hold it, and moved out to
   hold every point of the location and every state it is entered with. The invariant is the
   intersection of the exits; the guard of an exit is its plane (a run leaving through it takes
   the transition observed there); a jump's reset is the minimum-norm affine fit of the states
   after it to those before, a switch's the identity.

The tree of CORA classifies points by thresholds on single states; the surfaces of the observed
switches are planes in any direction, need no tree, and carry hysteresis as it is observed (each
direction of a switch has its own surface). On exact runs of the bouncing ball the identified
automaton has one location with the ball's flow and its floor, and its runs are closer to the data
than those of CORA's `identify` (mean distance over the first second below CORA's 0.164,
`tests/dynamics/hybrid_automaton/test_hybrid_automaton_identify.cpp`). On the room heating
it finds the four locations from eight runs. The result depends on how well the runs cover the
locations: a location seen in few points can merge with another (its flow then fits neither), and
a run of the automaton that enters a location outside its invariant, away from every observed
crossing, stops there (NaN, as CORA's `simulate`); the examples report such runs.

## On the GPU

Everything but the linear programs (with the active-set method of `"frob"`), the
outlier and recursion decisions, the labels of the clustering, the exit surfaces and the
Levenberg-Marquardt decisions (a few numbers) runs on the device of the data: the general output model, the deviations, the cost and its gradient, the candidates of
the identification and their simulation, the sensitivities of the fits, and the reachable sets of
the ARX models. The supports of sparse regression and the choice of a nested template are decided
on the host. Run on a machine with CUDA:

```bash
ctest --test-dir build -R "linear_sys_dt|trajectory|linear_sys_identify|linear_arx|nonlinear_arx|nonlinear_sys_dt_identify|nonlinear_sys_identify|nonlinear_sys_dt_conform|nonlinear_sys_dt_general_output_model|hybrid_automaton_simulate|hybrid_automaton_identify|kmeans"   # device-parametrised: "torch:cuda"
build/examples/cpp/example_linear_sys_dt_conform_02_gpu
build/examples/cpp/example_arx_identify_02_gpu
python examples/python/example_linear_sys_dt_conform_03_gpu.py
python examples/python/example_arx_identify_02_gpu.py
python -m unittest tests/python/test_linear_sys_dt.py tests/python/test_identification.py
```

## CORALean

CORALean formalizes `linearSysDT` (`computeGOFloat`, `simulate`, `reach`), `LinearSysDT.identify`,
`LinearSys.identify`, `LinearSysDT.IsConformDyn`, `NonlinearSysDT.identify`,
`NonlinearSys.identify`, `LinearARX` (`simulate`, `computeGOFloat`, `reachOutExact`, `identify`,
`ofObserver`, `ofCharpoly`), `NonlinearARX` (`simulate`, `computeGOFloat`,
`toNonlinearSysDTFloat`), `NonlinearSysDT.computeGOFloat` and the outlier search
(`Conform.searchOutliers`, with its optimality theorem), but its oracle does not serve them yet; the requests are in
[oracle-requests.md](oracle-requests.md), and the rows are oracle debt until then. Their tests are
property tests and comparisons with MATLAB CORA. CORALean has no hybrid identification or
simulation, no active-set program and no k-means; those are CORA.cpp only.

## References

1. L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5), 2026.
2. M. Althoff, J. M. Dolan. "Reachability computation of low-order models for the safety
   verification of high-order road vehicle models", ACC 2012, pp. 3559-3566.
3. S. B. Liu, B. Schuermann, M. Althoff. "Guarantees for real robotic systems: unifying formal
   controller synthesis and reachset-conformant identification", IEEE Transactions on Robotics
   39(5), 2023, pp. 3776-3790.
4. S. B. Liu, M. Althoff. "Reachset conformance of forward dynamic models for the formal analysis
   of robots", IROS 2018, pp. 370-376.
5. J. L. Proctor, S. L. Brunton, J. N. Kutz. "Dynamic mode decomposition with control", SIAM
   Journal on Applied Dynamical Systems 15(1), 2016, pp. 142-161.
6. S. L. Brunton, J. L. Proctor, J. N. Kutz. "Discovering governing equations from data by sparse
   identification of nonlinear dynamical systems", PNAS 113(15), 2016, pp. 3932-3937.
7. L. Luetzow, M. Althoff. "Reachability analysis of ARMAX models", CDC 2023, pp. 7027-7034.
8. J. Nocedal, S. J. Wright. "Numerical Optimization", 2nd ed., Springer, 2006.
9. L. Luetzow, M. Eichelbeck, M. J. Kochenderfer, M. Althoff. "Zono-conformal prediction:
   zonotope-based uncertainty quantification for regression and classification tasks", Journal of
   Machine Learning Research, 2025.
10. L. Luetzow, M. Althoff. "Recursive identification of reachset-conformant models using
    constraint underapproximation", ACC 2025.
11. D. Arthur, S. Vassilvitskii. "k-means++: the advantages of careful seeding", SODA 2007,
    pp. 1027-1035.
12. G. Ferrari-Trecate, M. Muselli, D. Liberati, M. Morari. "A clustering technique for the
    identification of piecewise affine systems", Automatica 39(2), 2003, pp. 205-217.
13. S. P. Lloyd. "Least squares quantization in PCM", IEEE Transactions on Information Theory
    28(2), 1982, pp. 129-137.
14. P. S. Bradley, O. L. Mangasarian. "k-plane clustering", Journal of Global Optimization 16(1),
    2000, pp. 23-32.
