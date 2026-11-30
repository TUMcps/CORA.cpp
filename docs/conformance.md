# Conformance and identification

Reachset conformance asks whether the reachable sets of a model hold every behaviour measured on
the real system (checking, CORA's `isconform`), and which uncertain sets make them do so at least
cost (synthesis, CORA's `conform`). Identification fits the model itself (CORA's `identify`).
CORA.cpp ports the mathematics and the guarantees of CORA's implementation [1, 2] and builds them
on `Tensor`, so that the data, the models and the costs live on any backend and device and, on
torch, pass gradients. Part of #213.

This page covers the first part: trajectories and test suites, the discrete-time linear system,
conformance of linear systems, and linear identification. Nonlinear systems, ARX models and the
hybrid automaton follow (see [Not yet](#not-yet)).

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
once and returns a `Trajectory`; `reach` is CORA's `linAlg = 'standard'`; `compute_go` gives the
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
`tests/cont_dynamics/linear_sys_dt/test_linear_sys_dt_conform_torch.cpp` and
`tests/python/test_linear_sys_dt.py`.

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

LinearSys has no constant input, so `LinearSys.identify` returns the system and `c` apart
(`LinearFit`; Python: a tuple).

## On the GPU

Everything but the linear program and the Levenberg-Marquardt decisions (a few numbers) runs on
the device of the data: the GO model, the deviations, the cost and its gradient, the candidates of
the identification and their simulation. Run on a machine with CUDA:

```bash
ctest --test-dir build -R "linear_sys_dt|trajectory|linear_sys_identify"   # device-parametrised: "torch:cuda"
build/examples/cpp/example_linear_sys_dt_conform_02_gpu
python examples/python/example_linear_sys_dt_conform_03_gpu.py
python -m unittest tests/python/test_linear_sys_dt.py
```

## CORALean

CORALean formalizes `linearSysDT` (`computeGOFloat`, `simulate`, `reach`), `LinearSysDT.identify`,
`LinearSys.identify` and `LinearSysDT.IsConformDyn`, but its oracle does not serve them yet; the
requests are in [oracle-requests.md](oracle-requests.md), and the rows are oracle debt until then.
Their tests are property tests and comparisons with MATLAB CORA.

## Not yet

Planned for the next part (stacked on this one): conformance and identification of
`nonlinearSysDT` and `nonlinearSys`, the classes `linearARX` and `nonlinearARX` (constructor,
`identify`, `reach`, `simulate`, `computeGO`, the conversion to `nonlinearSysDT`),
`linearSysDT.linearARX`, `hybridAutomaton.identify`, and the options of `conform` that this part
leaves out: the cost `"frob"` (a quadratic program), random rotations of the interval norm
(`numRotations`), outlier detection, the recursive methods and classification tasks.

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
